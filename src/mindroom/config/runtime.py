"""Validate configuration against the runtime and load its authored YAML source."""

from __future__ import annotations

import hashlib
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from pydantic import ValidationError

from mindroom.agent_cli.shell_contract import SHELL_FUNCTION
from mindroom.config.agent import AgentConfig
from mindroom.config.contacts import CONTACT_CONTROL_TOOLS
from mindroom.config.generated_agents import expand_generated_agents
from mindroom.config.legacy_access import (
    migrate_access_config_data,
    persist_access_migration,
    validate_access_migration_source,
)
from mindroom.config.legacy_fields import (
    approval_rule_a_file_rename_escapes,
    retired_action_argument_approval_error,
    retired_builtin_approval_error,
    retired_consolidated_approval_error,
    retired_tool_message,
)
from mindroom.config.main import (
    CONFIG_LOAD_USER_ERROR_TYPES,
    Config,
    ConfigRuntimeValidationError,
    config_validation_summary,
    format_invalid_config_message,
)
from mindroom.config.models import ToolConfigEntry, unsupported_level_message
from mindroom.config.personal_agents import (
    PersonalAgentRoster,
    apply_user_overrides,
    expand_personal_agents,
    personal_agent_roster_lock_path,
    read_personal_agent_roster_file,
)
from mindroom.config.resolution import agent_policy, agent_tool_facts, memory_plugin_selectors
from mindroom.config.retired_tool_renames import RETIRED_CONSOLIDATED_FUNCTIONS
from mindroom.config.worker_backend import scratch_workers_enabled
from mindroom.config.yaml_includes import (
    attach_partial_source_files,
    load_yaml_config_source_with_digests,
)
from mindroom.file_locks import advisory_file_lock
from mindroom.logging_config import get_logger
from mindroom.runtime_env_policy import SANDBOX_RUNTIME_ENV_BY_KEY
from mindroom.tool_system import plugins
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.computer_provider import (
    resolve_computer_browser_provider,
    worker_computer_enabled_for_agent,
)
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.tool_system.registry import ToolMetadataValidationError
from mindroom.tool_system.settings import (
    ToolConfigOverrideError,
    offered_functions,
    validate_authored_tool_entry_overrides,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection
    from pathlib import Path

    from mindroom.config.plugin import PluginEntryConfig
    from mindroom.constants import RuntimePaths
    from mindroom.mcp.config import MCPServerConfig
    from mindroom.tool_system.plugin_imports import SkippedPlugin
    from mindroom.tool_system.registry import ToolRegistry

__all__ = [
    "load_config",
    "load_config_or_user_error",
    "validate_config_with_runtime",
    "validate_config_with_runtime_tools",
    "validate_loaded_config_source",
    "validate_tool_registry",
]

_APPROVED_EGRESS_ENABLED_ENV = "MINDROOM_APPROVED_EGRESS_ENABLED"

type _CandidateRegistry = tuple[ToolRegistry, tuple[SkippedPlugin, ...]]

logger = get_logger(__name__)


def validate_config_with_runtime(
    data: object,
    runtime_paths: RuntimePaths,
    *,
    tolerate_plugin_load_errors: bool = False,
    roster: PersonalAgentRoster | None = None,
) -> Config:
    """Validate config data against one explicit runtime context, adding the agents of the personal agent roster.

    A candidate `roster` replaces the stored one, and generated agents it makes invalid raise instead of being left out.
    """
    return validate_config_with_runtime_tools(
        data,
        runtime_paths,
        tolerate_plugin_load_errors=tolerate_plugin_load_errors,
        roster=roster,
    )[0]


def validate_config_with_runtime_tools(
    data: object,
    runtime_paths: RuntimePaths,
    *,
    tolerate_plugin_load_errors: bool = False,
    roster: PersonalAgentRoster | None = None,
    read_personal_agent_roster: bool = True,
    tool_registry_overlay: Callable[[Config, ToolRegistry], ToolRegistry] | None = None,
) -> tuple[Config, ToolRegistry, tuple[SkippedPlugin, ...]]:
    """Validate a config and retain the candidate tools and plugin skips for the config actually returned.

    Without an explicit roster, headless callers can opt out of reading it and validate the templates offline.
    """
    candidate = roster is not None
    allow_unexpanded_personal_agents = roster is None and not read_personal_agent_roster
    roster = PersonalAgentRoster() if allow_unexpanded_personal_agents else roster
    try:
        roster = read_personal_agent_roster_file(runtime_paths) if roster is None else roster
        expansion = expand_personal_agents(data, None if allow_unexpanded_personal_agents else roster.entries)
    except ValueError as exc:
        raise ConfigRuntimeValidationError(str(exc)) from exc

    # Created agents are expanded later, but their reserved names are never future template probes.
    created_agent_names = frozenset(entry.agent_name for entry in roster.created)
    load_candidate = (
        partial(plugins.candidate_tool_registry, runner_mode=True)
        if runtime_paths.env_flag(SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"])
        else plugins.candidate_tool_registry
    )
    base_inputs: tuple[list[PluginEntryConfig], dict[str, MCPServerConfig], dict[str, str], str | None] | None = None
    base_registry: _CandidateRegistry | None = None

    def candidate_registry(config: Config) -> _CandidateRegistry:
        nonlocal base_inputs, base_registry
        inputs = config.plugins, config.mcp_servers, memory_plugin_selectors(config), config.model_stage
        if base_registry is None:
            base_inputs, base_registry = inputs, load_candidate(config, runtime_paths)
            return base_registry
        return base_registry if inputs == base_inputs else load_candidate(config, runtime_paths)

    config, tools, skipped = _validate_runtime_data(
        expansion.data,
        runtime_paths,
        candidate_registry,
        tolerate_plugin_load_errors=tolerate_plugin_load_errors,
        tool_registry_overlay=tool_registry_overlay,
        created_agent_names=created_agent_names,
        allow_unexpanded_personal_agents=allow_unexpanded_personal_agents,
    )
    if expansion.probe_data is not None:
        # A template or override nobody uses yet must fail now, not at a later reload that onboards someone.
        try:
            _validate_runtime_data(
                expansion.probe_data,
                runtime_paths,
                candidate_registry,
                tolerate_plugin_load_errors=tolerate_plugin_load_errors,
                tool_registry_overlay=tool_registry_overlay,
                created_agent_names=created_agent_names,
                allow_unexpanded_personal_agents=allow_unexpanded_personal_agents,
            )
        except (ValidationError, ConfigRuntimeValidationError) as exc:
            msg = f"personal_agents would generate an invalid agent for a new user: {config_validation_summary(exc)}"
            raise ConfigRuntimeValidationError(msg) from exc
    settings = config.personal_rooms
    instance = expansion.instances.get(settings.agent) if settings is not None else None
    if settings is not None and instance is not None:
        # A generated agent serves personal rooms only through its template.
        msg = (
            f"personal_rooms.agent names {settings.agent}, which personal_agents.{instance.template} generates; "
            f"name the template {instance.template} instead"
        )
        raise ConfigRuntimeValidationError(msg)
    config.record_personal_agent_expansion(expansion.instances, expansion.call_templates, expansion.call_agents)
    # Pass two builds every generated agent from pass one, so a creator's own edits never change what it grants.
    generated_data, generated = expand_generated_agents(config, cast("dict[str, Any]", expansion.data), roster)
    if generated_data is not None:
        try:
            config, tools, skipped = _validate_runtime_data(
                generated_data,
                runtime_paths,
                candidate_registry,
                tolerate_plugin_load_errors=tolerate_plugin_load_errors,
                tool_registry_overlay=tool_registry_overlay,
                created_agent_names=created_agent_names,
                allow_unexpanded_personal_agents=allow_unexpanded_personal_agents,
            )
        except (ValidationError, ConfigRuntimeValidationError) as exc:
            if candidate:
                raise
            # Edits and created agents wait for a fix; the owners keep their agents and loading never breaks.
            logger.warning("generated_agents_invalid", error=str(exc))
        config.record_personal_agent_expansion(expansion.instances, expansion.call_templates, expansion.call_agents)
    config.record_generated_agents(generated, added_agents_section=isinstance(data, dict) and "agents" not in data)
    return config, tools, skipped


def _validate_runtime_data(
    data: object,
    runtime_paths: RuntimePaths,
    candidate_registry: Callable[[Config], _CandidateRegistry],
    *,
    tolerate_plugin_load_errors: bool,
    created_agent_names: frozenset[str],
    allow_unexpanded_personal_agents: bool,
    tool_registry_overlay: Callable[[Config, ToolRegistry], ToolRegistry] | None = None,
) -> tuple[Config, ToolRegistry, tuple[SkippedPlugin, ...]]:
    config = Config.model_validate(
        data,
        context={
            "runtime_paths": runtime_paths,
            "allow_unexpanded_personal_agents": allow_unexpanded_personal_agents,
        },
    )
    config.record_reserved_created_agent_names(created_agent_names)
    # A sandbox runner runs tool calls, never a model, and its config snapshot carries no models.
    runner_mode = runtime_paths.env_flag(SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"])
    if not runner_mode:
        _validate_model_references(config)
    _validate_model_extra_kwargs(config, runtime_paths)
    # A deployment switch, never authored: it gives agents the approved_egress tool and its approval rule.
    config.record_approved_egress(enabled=runtime_paths.env_flag(_APPROVED_EGRESS_ENABLED_ENV))

    try:
        tools, skipped = candidate_registry(config)
        if skipped and not tolerate_plugin_load_errors:
            raise skipped[0].error
        if tool_registry_overlay is not None:
            tools = tool_registry_overlay(config, tools)
        _validate_tool_registry(config, tools)
    except (PluginValidationError, ToolConfigOverrideError, ToolMetadataValidationError) as exc:
        raise ConfigRuntimeValidationError(str(exc)) from exc
    if not runner_mode:
        for name, agent in config.agents.items():
            if not agent.thread_workers:
                continue
            if scratch_workers_enabled(runtime_paths):
                msg = f"agents.{name}.thread_workers is incompatible with the scratch-only Kubernetes backend."
                raise ConfigRuntimeValidationError(msg)
            if worker_computer_enabled_for_agent(name, config, runtime_paths) and isinstance(
                resolve_computer_browser_provider(name, config, runtime_paths, tools=tools),
                str,
            ):
                msg = (
                    f"agents.{name}.thread_workers is incompatible with Computer; disable thread_workers "
                    "for this agent to keep its browser, preview services, and network grants on one worker."
                )
                raise ConfigRuntimeValidationError(msg)
    return config, tools, skipped


def _validate_model_references(config: Config) -> None:
    """Reject a model choice of a configured entity, room, or enabled feature that names no configured model.

    Runtime validation of a model-running process only: a config without agents or teams runs no model.
    """
    references = [(f"agents.{name}.model", agent.model) for name, agent in config.agents.items()]
    references += [(f"teams.{name}.model", team.model) for name, team in config.teams.items()]
    if config.agents or config.teams:
        references.append(("router.model", config.router.model))
    references += [(f"room_models.{room}", model) for room, model in config.room_models.items()]
    references += [
        (f"room_thread_summary_models.{room}", model) for room, model in config.room_thread_summary_models.items()
    ]
    if config.defaults.thread_summary_model is not None:
        references.append(("defaults.thread_summary_model", config.defaults.thread_summary_model))
    if config.defaults.composer_edit_model is not None:
        references.append(("defaults.composer_edit_model", config.defaults.composer_edit_model))
    if config.voice.enabled:
        references.append(("voice.intelligence.model", config.voice.intelligence.model))
    for path, model in references:
        if reason := unsupported_level_message(config.models, model):
            msg = f"{path}: {reason}"
            raise ConfigRuntimeValidationError(msg)
    unknown = [f"{path}: {model!r}" for path, model in references if model not in config.models]
    if unknown:
        available = ", ".join(sorted(config.models)) or "none"
        msg = f"Unknown model for {'; '.join(unknown)}. Configured models: {available}"
        raise ConfigRuntimeValidationError(msg)


def _validate_model_extra_kwargs(config: Config, runtime_paths: RuntimePaths) -> None:
    """Reject an ``extra_kwargs`` key the route serving its model does not accept, naming the model."""
    if not config.models:
        return

    # why-lazy: the provider registry pulls tiktoken and httpx2 into the sandbox runner.
    from mindroom.providers.registry import check_extra_kwargs  # noqa: PLC0415

    for model_name, model_config in config.models.items():
        try:
            check_extra_kwargs(model_config, runtime_paths)
        except ValueError as exc:
            msg = f"models.{model_name}: {exc}"
            raise ConfigRuntimeValidationError(msg) from exc


def _validate_authored_tool_entry(
    config: Config,
    entry: ToolConfigEntry,
    *,
    config_path_prefix: str,
    tools: ToolRegistry,
) -> None:
    """Validate one authored tool entry against the validation snapshot of the tools this config can build."""
    if guidance := retired_tool_message(entry.name):
        msg = f"{config_path_prefix}: {guidance}"
        raise ToolConfigOverrideError(msg)

    tool_validation_snapshot = tools.validation_snapshot
    validation_info = tool_validation_snapshot.get(entry.name)
    if entry.name not in tool_validation_snapshot and not config.is_tool_preset(entry.name):
        if tools.unresolved_plugin_sources:
            logger.warning(
                "Unknown tool may belong to a plugin whose tool names could not be resolved; "
                "disabling it for this run (verify the tool name is not a typo)",
                config_path=config_path_prefix,
                tool_name=entry.name,
                unresolved_plugin_sources=sorted(tools.unresolved_plugin_sources),
            )
            return
        msg = f"{config_path_prefix}.{entry.name}: Unknown tool '{entry.name}'."
        raise ToolConfigOverrideError(msg)
    if validation_info is not None and validation_info.unavailable_due_to_plugin_load_error:
        logger.warning(
            "Plugin tool unavailable because plugin failed to load",
            config_path=config_path_prefix,
            tool_name=entry.name,
        )
        return

    validate_authored_tool_entry_overrides(
        entry.name,
        entry.overrides,
        config_path_prefix=config_path_prefix,
        tool_metadata=tool_validation_snapshot,
    )


def validate_tool_registry(config: Config, tools: ToolRegistry) -> None:
    """Validate authored tool references, overrides, and approval rules against one tool registry."""
    try:
        _validate_tool_registry(config, tools)
    except (ToolConfigOverrideError, ToolMetadataValidationError) as exc:
        raise ConfigRuntimeValidationError(str(exc)) from exc


def _validate_tool_registry(config: Config, tools: ToolRegistry) -> None:
    """Validate authored tool references, overrides, and approval rules against ``tools``."""
    entries = [(f"defaults.tools[{index}]", entry) for index, entry in enumerate(config.defaults.tools)] + [
        (f"agents.{agent_name}.tools[{index}]", entry)
        for agent_name, agent_config in config.agents.items()
        for index, entry in enumerate(agent_config.tools)
    ]
    for config_path_prefix, entry in entries:
        _validate_authored_tool_entry(
            config,
            entry,
            config_path_prefix=config_path_prefix,
            tools=tools,
        )
    _validate_retired_worker_tools(config)
    _validate_listen_tools(config, tools)
    _validate_tailnet_ssh_tools(config, tools)

    if not config.tool_approval.rules:
        return
    enabled_toolkits, agents_by_function, template_functions = _approval_tool_availability(
        config,
        {entry.name for _, entry in entries},
        tools,
    )
    if "filesystem" in enabled_toolkits:
        elsewhere = {
            function
            for name in tools
            if name != "filesystem" and (metadata := tools.get(name)) is not None
            for function in metadata.function_names or ()
        }
        if (
            escaped := approval_rule_a_file_rename_escapes(
                config.tool_approval.rules,
                elsewhere,
                agent_names=config.agents.keys(),
            )
        ) is not None:
            msg = f"{escaped}, which another rule or the default now decides; rewrite the rules for the new names."
            raise ToolConfigOverrideError(msg)
    _validate_retired_consolidated_approval_rules(
        config,
        enabled_toolkits,
        agents_by_function,
        template_functions,
        config.agents.keys() | config.reserved_created_agent_names,
        tools,
    )


def _approval_tool_availability(
    config: Config,
    authored_tool_names: set[str],
    tools: ToolRegistry,
) -> tuple[set[str], dict[str, set[str]], set[str]]:
    """Return the legacy toolkit union, concrete function owners, and future template functions."""
    enabled_toolkits, template_functions = _template_approval_availability(config, tools)
    enabled_toolkits.update(config.expand_tool_names(list(authored_tool_names)))
    # Teams call tools as their members, personal/generated agents expand into config.agents, and worker_tools
    # controls placement, not grants. Use resolved entries and authored filters, independent of saved credentials.
    agents_by_function: dict[str, set[str]] = {}
    for agent_name in config.agents:
        for entry in resolve_agent_tools(config, agent_name, tools).candidates():
            enabled_toolkits.add(entry.name)
            if (metadata := tools.get(entry.name)) is not None:
                functions, _ = offered_functions(metadata, entry.tool_config_overrides)
                for function in functions or ():
                    agents_by_function.setdefault(function, set()).add(agent_name)
    if config.defaults.desktop_pairing == "self_service" and tools.available("desktop"):
        enabled_toolkits.add("desktop")
    return enabled_toolkits, agents_by_function, template_functions


def _template_approval_availability(config: Config, tools: ToolRegistry) -> tuple[set[str], set[str]]:
    """Resolve every template variant without assigning its tools to any concrete agent."""
    toolkits = {"agent_manager"} if config.personal_agents else set()
    functions: set[str] = set()
    for name, template in config.personal_agents.items():
        base = template.agent.model_dump(exclude_unset=True)
        for overrides in ({}, *template.users.values()):
            try:
                agent = (
                    AgentConfig.model_validate(apply_user_overrides(base, overrides)) if overrides else template.agent
                )
            except ValidationError:
                # The generated-agent template validator reports malformed overrides with their exact path.
                continue
            toolkits.update(config.expand_tool_names(agent.tool_names))
            # Use the template key only to look up its tools; it is not an approval probe or a runtime agent.
            template_config = config.model_copy(update={"agents": {name: agent}})
            for entry in resolve_agent_tools(template_config, name, tools).candidates():
                toolkits.add(entry.name)
                if (metadata := tools.get(entry.name)) is not None:
                    functions.update(offered_functions(metadata, entry.tool_config_overrides)[0] or ())
    return toolkits, functions


def _validate_retired_consolidated_approval_rules(
    config: Config,
    enabled_toolkits: set[str],
    agents_by_function: dict[str, set[str]],
    template_functions: set[str],
    known_agent_names: Collection[str],
    tools: ToolRegistry,
) -> None:
    """Fail closed when approval rules target retired function names of enabled consolidated toolkits."""
    if (
        "slack" in enabled_toolkits
        and "triggers" in enabled_toolkits
        and (
            slack_watch_error := retired_builtin_approval_error(
                "slack_watch",
                config.tool_approval.rules,
                config.tool_approval.default,
                config.tool_approval.timeout_days,
                agent_names=config.agents.keys(),
            )
        )
        is not None
    ):
        raise ToolConfigOverrideError(slack_watch_error)

    if (
        action_arg_error := retired_action_argument_approval_error(
            enabled_toolkits,
            config.tool_approval.rules,
        )
    ) is not None:
        raise ToolConfigOverrideError(action_arg_error)

    # Skills is a generated toolkit (and workspace skills can appear at runtime), so always validate it.
    toolkit_checks: list[tuple[str, dict[str, str], bool | None]] = []
    for toolkit_name in sorted(enabled_toolkits | {"skills"}):
        builtin_renames = RETIRED_CONSOLIDATED_FUNCTIONS.get(toolkit_name)
        strict_toolkit = toolkit_name
        metadata = tools.entries.get(toolkit_name)
        prefixed_builtin = False
        if (
            builtin_renames is None
            and metadata is not None
            and (base_service := metadata.dependency_extra) is not None
            and base_service in RETIRED_CONSOLIDATED_FUNCTIONS
            and toolkit_name.endswith(f"_{base_service}")
        ):
            prefixed_builtin = True
            strict_toolkit = base_service
            base_renames = RETIRED_CONSOLIDATED_FUNCTIONS[base_service]
            prefix = toolkit_name.removesuffix(f"_{base_service}")
            if all(f"{prefix}_{new}" in metadata.function_names for new in set(base_renames.values())):
                builtin_renames = {f"{prefix}_{old}": f"{prefix}_{new}" for old, new in base_renames.items()}
        declared_renames = metadata.retired_functions if metadata is not None else None
        renames = {**(builtin_renames or {}), **(declared_renames or {})}
        toolkit_checks.append(
            (strict_toolkit, renames, True if declared_renames and not prefixed_builtin else None),
        )
    if (
        consolidated_error := retired_consolidated_approval_error(
            toolkit_checks,
            config.tool_approval.rules,
            config.tool_approval.default,
            config.tool_approval.timeout_days,
            agent_names=config.agents.keys(),
            projected_agents_by_function=agents_by_function,
            projected_template_functions=template_functions,
            known_agent_names=known_agent_names,
        )
    ) is not None:
        raise ToolConfigOverrideError(consolidated_error)


def _validate_tailnet_ssh_tools(config: Config, tools: ToolRegistry) -> None:
    """Refuse an SSH opt-in when the turn can offer another toolkit's shell instead."""
    for name, agent in config.agents.items():
        if not agent.tailnet_ssh:
            continue
        entries = resolve_agent_tools(config, name, tools).candidates()
        shell_index = next((i for i, entry in enumerate(entries) if entry.name == "shell"), None)
        if shell_index is None:
            continue
        # Native functions beat MCP regardless of order. Stored settings can re-enable a declared function.
        for entry in entries[:shell_index]:
            metadata = tools.entries[entry.name]
            if metadata.mcp_server_id is not None:
                continue
            if not metadata.function_names or SHELL_FUNCTION in metadata.function_names:
                msg = (
                    f"agents.{name}.tailnet_ssh: Toolkit {entry.name!r} can take precedence for {SHELL_FUNCTION}. "
                    "List 'shell' first."
                )
                raise ToolConfigOverrideError(msg)


def _validate_retired_worker_tools(config: Config) -> None:
    """Reject retired names in worker routing without routing any replacement implicitly."""
    scopes = [
        ("defaults", config.defaults.worker_tools),
        *((f"agents.{name}", agent.worker_tools) for name, agent in config.agents.items()),
    ]
    for scope, names in scopes:
        for index, name in enumerate(names or ()):
            if guidance := retired_tool_message(name):
                msg = f"{scope}.worker_tools[{index}]: {guidance}"
                raise ConfigRuntimeValidationError(msg)


def _validate_listen_tools(config: Config, tools: ToolRegistry) -> None:
    """Reject a ``listen.tools`` entry whose toolkit this config cannot build, posts, or the agent's tools leave out.

    A ``toolkit.function`` entry must also name a function the toolkit declares, as a turn keeps only exact names.
    A preset is refused, as a turn keeps only exact names, and so is a tool that acts with the agent's authority
    beyond the room, such as ``delegate``, whose child runs would not be held to this list.

    A silent turn narrows the agent's own tools to this list and never adds one, so the default list is checked too:
    a listening agent without ``memory`` or ``react`` must name the tools it listens with.
    """
    if not any(agent.listen is not None for agent in config.agents.values()):
        return

    # why-lazy: personas pulls json5 and tiktoken into the sandbox runner.
    from mindroom.delegation.personas import declared_function_names, missing_persona_tool  # noqa: PLC0415

    for agent_name, agent in config.agents.items():
        if agent.listen is None:
            continue
        facts = agent_tool_facts(config, agent_name, policy=agent_policy(config, agent_name))
        own_tools = {*facts.tool_names, *facts.injected}
        for index, name in enumerate(agent.listen.tools):
            toolkit = name.partition(".")[0]
            config_path_prefix = f"agents.{agent_name}.listen.tools[{index}]"
            _validate_authored_tool_entry(
                config,
                ToolConfigEntry(name=toolkit),
                config_path_prefix=config_path_prefix,
                tools=tools,
            )
            if toolkit == "matrix_message":
                msg = (
                    f"{config_path_prefix}.{toolkit}: Tool 'matrix_message' posts to the room, "
                    "which a silent turn never does; use react to acknowledge."
                )
                raise ToolConfigOverrideError(msg)
            if config.is_tool_preset(toolkit):
                msg = f"{config_path_prefix}.{toolkit}: Tool '{toolkit}' is a preset; list its tools instead."
                raise ToolConfigOverrideError(msg)
            if toolkit in CONTACT_CONTROL_TOOLS:
                msg = (
                    f"{config_path_prefix}.{toolkit}: Tool '{toolkit}' acts with the agent's authority "
                    "beyond the room, which a silent turn never does."
                )
                raise ToolConfigOverrideError(msg)
            if toolkit not in own_tools:
                msg = (
                    f"{config_path_prefix}.{toolkit}: Tool '{toolkit}' is not one of the agent's tools; "
                    f"add it to agents.{agent_name}.tools."
                )
                raise ToolConfigOverrideError(msg)
            if missing_persona_tool((name,), {toolkit: declared_function_names(toolkit, tools)}):
                msg = f"{config_path_prefix}.{name}: Tool '{toolkit}' has no function '{name.partition('.')[2]}'."
                raise ToolConfigOverrideError(msg)


def validate_loaded_config_source(
    data: dict[str, Any],
    source_digests: dict[Path, str],
    original: bytes,
    runtime_paths: RuntimePaths,
    *,
    uses_includes: bool,
    tolerate_plugin_load_errors: bool = False,
    validate_change: Callable[[Config], None] | None = None,
) -> Config:
    """Validate and, when needed, persist one already-parsed config source."""
    path = runtime_paths.config_path
    source_files = frozenset(source_digests)

    try:
        validate_access_migration_source(data, uses_includes=uses_includes)
        migration = migrate_access_config_data(data)
        config = validate_config_with_runtime(
            migration.data,
            runtime_paths,
            tolerate_plugin_load_errors=tolerate_plugin_load_errors,
        )
        if validate_change is not None:
            validate_change(config)
        if migration.changed:
            # Config commits write under this lock, so the migration's compare-and-replace cannot lose one.
            with advisory_file_lock(personal_agent_roster_lock_path(runtime_paths)):
                persisted = persist_access_migration(path, original, migration.data)
            source_digests = {path.resolve(): hashlib.sha256(persisted).hexdigest()}
    except CONFIG_LOAD_USER_ERROR_TYPES as exc:
        # Parsing succeeded, so the full file set is known; expose it the same
        # way as parse-time failures so reload watchers keep covering it.
        attach_partial_source_files(exc, source_files, uses_includes=uses_includes)
        raise
    config.record_source_metadata(path, source_digests, uses_includes=uses_includes)
    return config


def load_config(
    runtime_paths: RuntimePaths,
    *,
    tolerate_plugin_load_errors: bool = False,
) -> Config:
    """Load and validate one config against an explicit runtime context."""
    path = runtime_paths.config_path
    if not path.exists():
        msg = f"Agent configuration file not found: {path}"
        raise FileNotFoundError(msg)

    original = path.read_bytes()
    data, source_digests, uses_includes = load_yaml_config_source_with_digests(path, source=original)
    config = validate_loaded_config_source(
        data,
        source_digests,
        original,
        runtime_paths,
        uses_includes=uses_includes,
        tolerate_plugin_load_errors=tolerate_plugin_load_errors,
    )
    logger.info("loaded_agent_configuration", path=str(path), source_file_count=len(config.source_files))
    logger.info("loaded_agent_configuration_count", agent_count=len(config.agents))
    return config


def load_config_or_user_error(
    runtime_paths: RuntimePaths,
    *,
    footer: str | None = None,
    tolerate_plugin_load_errors: bool = False,
) -> tuple[Config | None, str | None]:
    """Load config or return one shared user-facing invalid-configuration message."""
    try:
        return load_config(
            runtime_paths,
            tolerate_plugin_load_errors=tolerate_plugin_load_errors,
        ), None
    except CONFIG_LOAD_USER_ERROR_TYPES as exc:
        return None, format_invalid_config_message(exc, footer=footer)
