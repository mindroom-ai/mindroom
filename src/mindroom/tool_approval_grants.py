"""Value helpers for bounded thread tool approval grants."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from pydantic import TypeAdapter, ValidationError

from mindroom.browser.call_limit import BROWSER_FUNCTION_NAMES
from mindroom.config.authored_overrides import AUTHORED_OVERRIDE_INHERIT
from mindroom.config.models import TOOL_PRESETS, ToolConfigEntry
from mindroom.config.tool_aliases import canonical_tool_name
from mindroom.credentials.manager import CredentialsUnreadableError, credential_layers, get_runtime_credentials_manager
from mindroom.custom_tools.ui_destinations import settings_destination_call, validate_ui_destination
from mindroom.mcp.config import resolved_mcp_tool_prefix
from mindroom.reactive_triggers.authoring import is_script_check_write
from mindroom.tool_system.placement import primary_owns_tool_settings
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.worker_routing import build_agent_toolkit_worker_target, build_requester_execution_identity

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.config.main import Config
    from mindroom.config.personal_agents import PersonalAgentTemplateConfig
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.registry import ToolRegistry

__all__ = [
    "ANY_ARGUMENTS",
    "AUTO_APPROVE_OPTIONS",
    "EXACT_ARGUMENTS",
    "SCHEDULED_SCOPE_OPTIONS",
    "ApprovalGrant",
    "ApprovalGrantRevocation",
    "ApprovalGrantScope",
    "ApprovalOperation",
    "ScheduledCallBinding",
    "approval_binding",
    "approval_timestamp",
    "canonical_arguments",
    "grant_operation",
    "is_current_grant_operation",
    "is_shell_toolkit",
    "requires_exact_chat_navigation_approval",
    "requires_exact_worker_approval",
    "valid_auto_approve_seconds",
    "validate_chat_navigation_approval_target",
]

AUTO_APPROVE_OPTIONS = (300, 600, 1800)
# How much of a scheduled tool call a requester approves while scheduling it.
EXACT_ARGUMENTS = "exact_arguments"
ANY_ARGUMENTS = "any_arguments"
SCHEDULED_SCOPE_OPTIONS = (EXACT_ARGUMENTS, ANY_ARGUMENTS)
_DESKTOP_GRANT_EXCLUSIONS = frozenset({"desktop_read", "desktop_control", "run_desktop_shell"})
_BROWSER_HOST_SCOPE = "browser-host:"
_TOOLKIT_SCOPE = "toolkit:"


def valid_auto_approve_seconds(value: object) -> bool:
    """Accept only explicitly supported integer durations."""
    return type(value) is int and value in AUTO_APPROVE_OPTIONS


def approval_binding(config: Config) -> str:
    """Fence grants when authored tool, agent, or provider bindings change."""
    # LEGACY_COMPAT: Timed grant and pending card bindings written before the recall section existed.
    # Legacy format: A digest of the complete config JSON without a recall section.
    # Last legacy release: v2026.12.690 at the recall feature base.
    # Handling: Omit only disabled recall from the binding; keep the full config when recall is enabled.
    # Coverage: tests/approval/test_policy_compatibility.py::test_disabled_recall_preserves_existing_grant_binding.
    exclude = None if config.recall.enabled else {"recall"}
    return hashlib.sha256(config.model_dump_json(exclude=exclude).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class ApprovalOperation:
    """One resolved operation shared by grant matching and human review."""

    binding: str
    tool_name: str
    mcp_server_id: str | None = None
    mcp_tool_name: str | None = None
    toolkit_scope: str | None = None

    @property
    def key(self) -> str:
        """Keep configuration identity private while binding the exact operation."""
        operation = [self.tool_name]
        if self.mcp_server_id is not None and self.mcp_tool_name is not None:
            operation.extend((self.mcp_server_id, self.mcp_tool_name))
        target = _BROWSER_HOST_SCOPE if self.tool_name in BROWSER_FUNCTION_NAMES else ""
        if self.toolkit_scope is not None:
            target = _TOOLKIT_SCOPE
            operation.append(self.toolkit_scope)
        return self.binding + ":" + target + json.dumps(operation, separators=(",", ":"))

    def scope_wire(self, scope_id: str, entity_name: str, invoking_agent: str) -> dict[str, object]:
        """Describe the same resolved target without exposing private bindings."""
        operation = {"tool_name": self.tool_name}
        if self.mcp_server_id is not None and self.mcp_tool_name is not None:
            operation.update(mcp_server_id=self.mcp_server_id, mcp_tool_name=self.mcp_tool_name)
        return {
            "id": scope_id,
            "entity_name": entity_name,
            "invoking_agent": invoking_agent,
            "operation": operation,
        }


def is_shell_toolkit(toolkit_name: str | None) -> bool:
    """Recognize persisted toolkit owners of built-in shell commands, including authored presets."""
    return toolkit_name == "shell" or "shell" in TOOL_PRESETS.get(toolkit_name or "", ())


def requires_exact_worker_approval(tool_name: str, toolkit_name: str | None) -> bool:
    """An exact shell worker grant binds one call and placement."""
    return tool_name == "run_worker_command" and is_shell_toolkit(toolkit_name)


def is_current_grant_operation(tool_name: str, operation: str) -> bool:
    """Reject persisted scopes for operations that can no longer receive the consent they offered."""
    target = operation.partition(":")[2]
    if tool_name == "run_worker_command":
        # A name-only operation cannot distinguish an exact-only shell command from a plugin homonym.
        return target.startswith(_TOOLKIT_SCOPE)
    # LEGACY_COMPAT: Pre-roster Desktop and Browser scopes did not bind a target.
    # Legacy format: action keys without a routing scope, last written by v2026.12.387 before multi-computer Desktop.
    # Handling: Reject Desktop scopes and Browser scopes without the host marker; exact-call approval is unaffected.
    # Coverage: tests/test_tool_approval_grants.py::test_pre_upgrade_desktop_offers_and_grants_are_stale_after_restart.
    return tool_name not in _DESKTOP_GRANT_EXCLUSIONS and (
        tool_name not in BROWSER_FUNCTION_NAMES or target.startswith(_BROWSER_HOST_SCOPE)
    )


@dataclass(frozen=True, slots=True)
class ApprovalGrantScope:
    """The conversation, requester, and responder that a card's timed approval binds to."""

    room_id: str
    thread_id: str | None
    requester_id: str
    # The entity whose conversation asked, and the journal principal of its Matrix account.
    entity_name: str
    responder_principal_id: str
    invoking_agent: str


_BUILTIN_ARGUMENT_SCOPES = {
    "memory": ("memory", "action"),
    "todo": ("todo", "action"),
    "scheduler": ("scheduler", "action"),
    "attachment": ("attachment", "action"),
}
_TOOL_ENTRIES = TypeAdapter(list[ToolConfigEntry])
_TOOLKIT_DISPATCH_SCOPED_ARGS: dict[tuple[str, str], str] = {
    ("file_generation", "generate_file"): "format",
    ("visualization", "create_chart"): "chart_type",
}


def _candidate_toolkits(config: Config, toolkit_name: str) -> list[str]:
    return config.expand_tool_names([canonical_tool_name(toolkit_name)])


def _toolkit_dispatch_scope(
    tool_name: str,
    *,
    tools: ToolRegistry | None,
    candidate_toolkits: list[str] | None,
) -> tuple[str, str] | None:
    if candidate_toolkits is not None:
        for candidate in candidate_toolkits:
            dispatch_arg = _TOOLKIT_DISPATCH_SCOPED_ARGS.get((candidate, tool_name))
            if dispatch_arg is not None and (tools is None or candidate in tools.entries):
                return candidate, dispatch_arg
        return None
    if tools is None:
        return None
    for (owner_toolkit, owner_tool), dispatch_arg in _TOOLKIT_DISPATCH_SCOPED_ARGS.items():
        if owner_tool == tool_name and owner_toolkit in tools.entries:
            return owner_toolkit, dispatch_arg
    return None


def _action_scoped_tool(
    config: Config,
    tool_name: str,
    *,
    tools: ToolRegistry | None,
    toolkit_name: str | None,
) -> tuple[str, str] | None:
    if (builtin_scope := _BUILTIN_ARGUMENT_SCOPES.get(tool_name)) is not None:
        return builtin_scope
    candidates = None if toolkit_name is None else _candidate_toolkits(config, toolkit_name)
    if (
        candidates is not None
        and (dispatch_scope := _toolkit_dispatch_scope(tool_name, tools=tools, candidate_toolkits=candidates))
        is not None
    ):
        return dispatch_scope
    if tools is None:
        return None
    if candidates is not None:
        return next(
            (
                (candidate, "action")
                for candidate in candidates
                if (metadata := tools.entries.get(candidate)) is not None and tool_name in metadata.action_scoped_grants
            ),
            None,
        )
    if any(tool_name in metadata.action_scoped_grants for metadata in tools.entries.values()):
        return tool_name, "action"
    return _toolkit_dispatch_scope(tool_name, tools=tools, candidate_toolkits=None)


def _is_host_browser_target(target: object) -> bool:
    return isinstance(target, str) and target.strip().lower() == "host"


def _has_non_host_browser_default(entries: list[ToolConfigEntry]) -> bool:
    return any(
        entry.name == "browser"
        and (target := entry.overrides.get("default_target", "host")) != AUTHORED_OVERRIDE_INHERIT
        and not _is_host_browser_target(target)
        for entry in entries
    )


def _has_non_host_template_browser_default(template: PersonalAgentTemplateConfig) -> bool:
    if _has_non_host_browser_default(template.agent.tools):
        return True
    try:
        return any(
            _has_non_host_browser_default(_TOOL_ENTRIES.validate_python(overrides["tools"]))
            for overrides in template.users.values()
            if "tools" in overrides
        )
    except ValidationError:
        return True  # A raw, malformed per-user override cannot establish a host-only default.


def _has_non_host_stored_browser_default(runtime_paths: RuntimePaths) -> bool:
    """Check both runtime stores conservatively when no invoking agent is known."""
    try:
        manager = get_runtime_credentials_manager(runtime_paths)
        shared = manager.shared_manager()
        stores = (manager,) if shared is manager else (manager, shared)
        return any(
            not _is_host_browser_target(
                (store.load_credentials("browser", fail_on_unreadable=True) or {}).get("default_target", "host"),
            )
            for store in stores
        )
    except (CredentialsUnreadableError, ValueError):
        return True


def _agent_browser_targets_computer(
    config: Config,
    agent_name: str,
    *,
    tools: ToolRegistry | None,
    runtime_paths: RuntimePaths | None,
    requester_id: str | None,
) -> bool:
    """Resolve the invoking agent's Browser target with the same authored-over-stored precedence as the toolkit."""
    try:
        agent = config.resolve_agent(agent_name)
        authored = next((entry.tool_config_overrides for entry in agent.tools.authored if entry.name == "browser"), {})
        if (target := authored.get("default_target", AUTHORED_OVERRIDE_INHERIT)) != AUTHORED_OVERRIDE_INHERIT:
            return not _is_host_browser_target(target)
        if runtime_paths is None:
            return False
        worker_target = build_agent_toolkit_worker_target(
            agent.policy.effective_execution_scope,
            agent_name,
            is_private=agent.policy.is_private,
            execution_identity=build_requester_execution_identity(
                agent_name=agent_name,
                runtime_paths=runtime_paths,
                requester_id=requester_id,
            ),
            runtime_paths=runtime_paths,
        )
        # Match resolve_tool_settings, but fail closed rather than ignoring an unreadable saved default.
        settings = credential_layers(
            "browser",
            credentials_manager=get_runtime_credentials_manager(runtime_paths),
            worker_target=worker_target,
            allowed_shared_services=config.get_worker_grantable_credentials(),
            primary_built_tool=primary_owns_tool_settings(
                "browser",
                tools if tools is not None else builtin_tool_registry(),
                runtime_paths=runtime_paths,
            ),
        ).load("browser", fail_on_unreadable=True)
        return not _is_host_browser_target((settings or {}).get("default_target", "host"))
    except (CredentialsUnreadableError, OSError, ValueError):
        return True  # Unknown routing or unreadable settings cannot establish a host-only default.


def _browser_targets_computer(
    config: Config,
    arguments: dict[str, object],
    *,
    tools: ToolRegistry | None,
    runtime_paths: RuntimePaths | None,
    agent_name: str | None,
    requester_id: str | None,
) -> bool:
    if arguments.get("computer") is not None:
        return True
    if (target := arguments.get("target")) is not None and target != "":
        return not _is_host_browser_target(target)
    # Host-only Browser offers hide `target`. Use the invoking agent's effective default when known.
    if agent_name is not None:
        return _agent_browser_targets_computer(
            config,
            agent_name,
            tools=tools,
            runtime_paths=runtime_paths,
            requester_id=requester_id,
        )
    return (
        _has_non_host_browser_default(config.defaults.tools)
        or any(_has_non_host_browser_default(agent.tools) for agent in config.agents.values())
        or any(_has_non_host_template_browser_default(template) for template in config.personal_agents.values())
        or (runtime_paths is not None and _has_non_host_stored_browser_default(runtime_paths))
    )


def validate_chat_navigation_approval_target(tool_name: str, arguments: Mapping[str, object]) -> None:
    """Reject invalid catalog targets before requesting or claiming scheduled Chat navigation approval."""
    if tool_name == "open_ui":
        validate_ui_destination(arguments.get("destination"), arguments.get("params"))
    elif tool_name == "open_settings":
        section = arguments.get("section", "general")
        if not isinstance(section, str):
            msg = "Use a Settings section name."
            raise ValueError(msg)
        validate_ui_destination(*settings_destination_call(section, arguments.get("setting")))


def requires_exact_chat_navigation_approval(
    config: Config,
    tool_name: str,
    arguments: dict[str, object],
    toolkit_name: str | None,
) -> bool:
    """Keep broad Chat navigation approvals within the original unfocused Settings pages."""
    if tool_name not in {"open_ui", "open_settings"} or (
        toolkit_name is not None and "chat_ui" not in _candidate_toolkits(config, toolkit_name)
    ):
        return False
    section = arguments.get("section", "general")
    if tool_name == "open_ui" or arguments.get("setting") is not None or not isinstance(section, str):
        return True
    try:
        wire = validate_ui_destination(*settings_destination_call(section)).wire
    except ValueError:
        return True
    return wire is None or wire.legacy_action != "open_settings"


def _grant_excluded(config: Config, tool_name: str, arguments: dict[str, object], toolkit_name: str | None) -> bool:
    if tool_name == "run_worker_command" and (not toolkit_name or is_shell_toolkit(toolkit_name)):
        return True
    # Pairings can change without changing an operation's config binding, even for an explicit computer selector.
    if tool_name in _DESKTOP_GRANT_EXCLUSIONS:
        return True
    if requires_exact_chat_navigation_approval(config, tool_name, arguments, toolkit_name):
        return True
    # Creating or replacing scheduled Python must never receive a timed grant, even without a registry.
    if tool_name == "triggers_write":
        action = arguments.get("action")
        return not isinstance(action, str) or not action.strip() or is_script_check_write(arguments)
    return False


def grant_operation(
    config: Config,
    tool_name: str,
    arguments: dict[str, object],
    *,
    tools: ToolRegistry | None = None,
    toolkit_name: str | None = None,
    runtime_paths: RuntimePaths | None = None,
    agent_name: str | None = None,
    requester_id: str | None = None,
) -> ApprovalOperation | None:
    """Bind a concrete tool operation, including generic MCP dispatch targets and action-dispatched tools."""
    if _grant_excluded(config, tool_name, arguments, toolkit_name) or (
        tool_name in BROWSER_FUNCTION_NAMES
        and _browser_targets_computer(
            config,
            arguments,
            tools=tools,
            runtime_paths=runtime_paths,
            agent_name=agent_name,
            requester_id=requester_id,
        )
    ):
        return None
    for server_id, server in config.mcp_servers.items():
        prefix = resolved_mcp_tool_prefix(server_id, server)
        if tool_name == f"{prefix}_call_tool":
            remote = arguments.get("tool_name")
            if not isinstance(remote, str) or not remote.strip():
                return None
            return ApprovalOperation(approval_binding(config), tool_name, server_id, remote)
    scope_owner = scope_value = None
    if (action_scope := _action_scoped_tool(config, tool_name, tools=tools, toolkit_name=toolkit_name)) is not None:
        scope_owner, dispatch_arg = action_scope
        dispatch_value = arguments.get(dispatch_arg)
        if not isinstance(dispatch_value, str) or not dispatch_value.strip():
            return None
        scope_value = dispatch_value.strip()
    toolkit_scope = toolkit_name if tool_name == "run_worker_command" else None
    return ApprovalOperation(approval_binding(config), tool_name, scope_owner, scope_value, toolkit_scope=toolkit_scope)


def approval_timestamp(timestamp_ns: int) -> str:
    """Render one fixed journal deadline on the Matrix wire."""
    return datetime.fromtimestamp(timestamp_ns / 1_000_000_000, UTC).isoformat()


def canonical_arguments(arguments: dict[str, object]) -> str:
    """Encode arguments the way approval digests do, so equal arguments compare equal."""
    return json.dumps(arguments, ensure_ascii=True, separators=(",", ":"), sort_keys=True, allow_nan=False)


@dataclass(frozen=True, slots=True)
class ScheduledCallBinding:
    """The call, task, and time one scheduled approval covers."""

    task_id: str
    room_id: str
    thread_id: str
    requester_id: str
    agent_name: str
    # The configured toolkit that owns the function, so a same-named function elsewhere never runs.
    toolkit_name: str
    tool_name: str
    # Canonical JSON of the approved arguments, executed as stored.
    arguments_json: str
    workflow_digest: str
    execute_at_ns: int


@dataclass(frozen=True, slots=True)
class ApprovalGrant:
    """Durable grant identity retained independently of retired approval cards."""

    grant_id: str
    room_id: str
    thread_id: str
    card_event_id: str
    requester_id: str
    entity_name: str
    invoking_agent: str
    operation: str
    expires_at_ns: int
    revoked_at_ns: int | None

    def wire(self) -> dict[str, object]:
        """Return the authoritative grant acknowledgement carried by a card edit."""
        return {
            "grant_id": self.grant_id,
            "expires_at": approval_timestamp(self.expires_at_ns),
            "revoked_at": None if self.revoked_at_ns is None else approval_timestamp(self.revoked_at_ns),
        }


@dataclass(frozen=True, slots=True)
class ApprovalGrantRevocation:
    """Ordered delivery identities returned by a durable revocation command."""

    original_delivery_id: str
    delivery_id: str
