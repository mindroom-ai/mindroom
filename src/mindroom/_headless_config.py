"""Preflight and plugin loading for headless invocations."""

from __future__ import annotations

import inspect
import re
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom._headless_workflow import workflow_problems
from mindroom.agent_cli.minimal_mode_preflight import minimal_mode_problems
from mindroom.config.resolution import agent_knowledge_base_ids, memory_backend, memory_search, uses_knowledge_graph
from mindroom.config.runtime import validate_config_with_runtime_tools
from mindroom.config.tool_aliases import canonical_tool_name
from mindroom.constants import resolve_runtime_paths
from mindroom.hooks.decorators import get_hook_metadata
from mindroom.logging_config import use_library_logging
from mindroom.matrix.state import matrix_state_for_runtime
from mindroom.runtime_env_policy import SESSION_STORAGE_PATH_ENV
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.tool_system.plugins import (
    HeadlessPluginOwnershipError,
    load_headless_plugins,
    mask_runtime_unavailable_tools,
    raise_if_required_plugin_skipped,
    validate_memory_plugins,
    with_toolkit_grants,
)
from mindroom.tool_system.registry import ToolMetadataValidationError
from mindroom.tool_system.toolkits import toolkit_worker_stand_ins
from mindroom.tool_system.worker_routing import build_tool_execution_identity

if TYPE_CHECKING:
    from collections.abc import Iterator
    from contextlib import AbstractContextManager

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.types import HookCallback
    from mindroom.tool_system.plugins import ConfigPlugins
    from mindroom.tool_system.registry import ToolkitGrants, ToolRegistry
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


__all__ = [
    "HeadlessConfigError",
    "ValidatedConfig",
    "build_ad_hoc_agent_config",
    "headless_storage",
    "isolate_session_storage",
    "load_and_check_plugins",
    "reachable_agents",
    "validate_config",
    "validated_config",
]

_ISOLATE_SESSION_STORAGE = ContextVar("headless_isolate_session_storage", default=False)


@contextmanager
def isolate_session_storage() -> Iterator[None]:
    """Keep CLI session databases in their private store, not an ambient dedicated volume."""
    token = _ISOLATE_SESSION_STORAGE.set(True)
    try:
        yield
    finally:
        _ISOLATE_SESSION_STORAGE.reset(token)


class HeadlessConfigError(ValueError):
    """A config, storage, workdir, or requester that a headless run cannot serve; ``problems`` names each reason."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("; ".join(problems))

    def __reduce__(self) -> tuple[type[HeadlessConfigError], tuple[list[str]]]:
        """Pickle by the problems, so the error keeps its message in another process, such as a process pool's."""
        return type(self), (self.problems,)


def build_ad_hoc_agent_config(
    model: str | Mapping[str, Any],
    provider: str,
    instructions: str | Sequence[str],
    tools: Sequence[str],
    *,
    requester_id: str | None,
) -> dict[str, Any]:
    """Build the ordinary, roomless config for a standalone SDK agent."""
    return {
        "administrators": ["@local:headless" if requester_id is None else requester_id],
        "models": {"default": {"provider": provider, "id": model} if isinstance(model, str) else dict(model)},
        "memory": {"backend": "none"},
        "agents": {
            "agent": {
                "display_name": "Agent",
                "model": "default",
                "instructions": [instructions] if isinstance(instructions, str) else list(instructions),
                "tools": list(tools),
                "include_default_tools": False,
            },
        },
    }


def headless_storage(storage: str | Path | None) -> AbstractContextManager[str | Path]:
    """Scope an SDK-owned temporary storage root, or borrow the caller's path."""
    return TemporaryDirectory(prefix="mindroom-headless-") if storage is None else nullcontext(storage)


def reachable_agents(config: Config, agent: str) -> frozenset[str]:
    """Return the lead or configured roster, including all their transitive delegatees."""
    roots = config.teams[agent].agents if agent in config.teams else (agent,)
    return frozenset(name for root in roots for name in config.get_agent_delegation_closure(root))


def _agent_problems(
    config: Config,
    runtime_paths: RuntimePaths,
    agent: str,
    *,
    tools: ToolRegistry,
) -> list[str]:
    """Return why ``agent`` or a subagent it may delegate to needs a running MindRoom or a Matrix room."""
    placement = tool_placement(runtime_paths, tools)
    allow_shell = config.defaults.allow_shell_without_worker
    problems = []
    # The closure can include absent delegatees when personal agents are unexpanded.
    for name in sorted(reachable_agents(config, agent) & config.agents.keys()):
        problems.extend(
            f"agent {name!r}: delegates to unknown agent {target!r}"
            for target in config.agents[name].delegate_to
            if target not in config.agents
        )
        if agent_knowledge_base_ids(config, name):
            problems.append(f"agent {name!r}: knowledge bases need a running MindRoom to index them")
        if memory_backend(config, name) == "file" and memory_search(config, name).mode == "semantic":
            problems.append(f"agent {name!r}: semantic memory_search needs a running MindRoom to index memory")
        if uses_knowledge_graph(config, name):
            problems.append(f"agent {name!r}: the knowledge graph needs a running MindRoom")
        agent_tools = resolve_agent_tools(config, name, tools)
        mcp_tools = {tool: tools.mcp_server_id(tool) for tool in agent_tools.tool_names}
        for tool, server_id in mcp_tools.items():
            if server_id is not None:
                server = config.mcp_servers.get(server_id)
                if server is not None and server.enabled and server.auth is not None:
                    problems.append(
                        f"agent {name!r}: OAuth-backed MCP server {server_id!r} (tool {tool!r}) needs a running MindRoom",
                    )
        routed = [
            tool for tool, sid in mcp_tools.items() if sid is None and agent_tools.runs_in_worker(tool, placement)
        ]
        if routed:
            problems.append(
                f"agent {name!r} runs {', '.join(routed)} in a worker; set its worker_tools: [] to run them here",
            )
        if "shell" in agent_tools.tool_names and not allow_shell:
            problems.append(
                f"agent {name!r}: shell runs in this process; set defaults.allow_shell_without_worker: true",
            )
    return problems


def _target_problems(
    config: Config,
    paths: RuntimePaths,
    name: str,
    tools: ToolRegistry,
    *,
    team: bool,
) -> list[str]:
    if team:
        if name not in config.teams:
            return [f"no team named {name!r} is configured"]
        try:
            config.assert_team_agents_supported(config.teams[name].agents, team_name=name)
        except ValueError as exc:
            return [str(exc)]
    elif name in config.teams:
        return [f"{name!r} is a team; run_turn serves agents only"]
    elif name not in config.agents:
        return [f"no agent named {name!r} is configured"]
    return _agent_problems(config, paths, name, tools=tools)


def _problems(
    config: Config,
    runtime_paths: RuntimePaths,
    agent: str,
    requester_id: str | None,
    workdir: Path | None,
    *,
    tools: ToolRegistry,
    team: bool,
) -> list[str]:
    problems = _target_problems(config, runtime_paths, agent, tools, team=team)
    problems.extend(_local_toolkit_problems(config, runtime_paths, tools))
    if requester_id is None:
        problems.append("administrators is empty; add the requester to it")
    elif requester_id not in config.administrators:
        problems.append(f"requester {requester_id!r} is not in administrators")
    if any(
        account.password or account.access_token
        for account in matrix_state_for_runtime(runtime_paths).accounts.values()
    ):
        problems.append(
            f"storage {runtime_paths.storage_root} holds a MindRoom instance's Matrix accounts; "
            "give headless runs a storage of their own",
        )
    if workdir is not None and not workdir.is_dir():
        problems.append(f"workdir {workdir} is not an existing directory")
    return problems


def _local_toolkit_problems(config: Config, paths: RuntimePaths, tools: ToolRegistry) -> list[str]:
    """Check explicit grants and effective filters without constructing any borrowed toolkit."""
    local_names = tools.local_tool_names
    if not local_names:
        return []
    problems = []
    for name, agent in config.agents.items():
        grant = tools.local_toolkits.get(name, {})
        problems.extend(
            f"agents.{name}.tools: in-process toolkit {entry.name!r} is not granted to this agent"
            for entry in agent.tools
            if entry.name in local_names and entry.name not in grant
        )
        if not grant:
            continue
        agent_tools = resolve_agent_tools(config, name, tools)
        for entry in agent_tools.facts.authored:
            if entry.name not in grant:
                continue
            try:
                agent_tools.functions_for(entry, paths, None, validate_filters=True)
            except ValueError as exc:
                problems.append(f"agent {name!r}, in-process toolkit {entry.name!r}: {exc}")
    return problems


def _check_mode(
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    tools: ToolRegistry,
    *,
    minimal: bool,
    workflow: bool,
) -> None:
    agent = identity.agent_name
    if minimal and (
        problems := minimal_mode_problems(config, paths, agent, identity, require_api_server=False, tools=tools)
    ):
        raise HeadlessConfigError([f"agent {agent!r}: {problem}" for problem in problems])
    if workflow:
        problems = workflow_problems(config, paths)
        if "workflow" not in resolve_agent_tools(config, agent, tools).tool_names:
            problems.insert(0, f"agent {agent!r} needs the workflow tool grant")
        if problems:
            raise HeadlessConfigError(problems)


@dataclass(frozen=True)
class _LocalExtensions:
    toolkits: ToolkitGrants
    hooks: tuple[HookCallback, ...]

    def _overlay(self, config: Config, tools: ToolRegistry) -> ToolRegistry:
        try:
            return with_toolkit_grants(tools, self.toolkits, config.mcp_servers)
        except ToolMetadataValidationError as exc:
            raise HeadlessConfigError([str(exc)]) from exc


def _toolkit_grant(agent: str, values: Sequence[Toolkit]) -> Mapping[str, Toolkit]:
    if not isinstance(values, Sequence) or isinstance(values, str | bytes):
        raise HeadlessConfigError([f"In-process toolkits for agent {agent!r} must be a sequence of Toolkit instances"])
    grant: dict[str, Toolkit] = {}
    for toolkit in values:
        if not isinstance(toolkit, Toolkit):
            raise HeadlessConfigError([f"In-process toolkits for agent {agent!r} must be Toolkit instances"])
        name = toolkit.name
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
            raise HeadlessConfigError([f"In-process toolkit for agent {agent!r} must have a valid tool name"])
        canonical = canonical_tool_name(name)
        if name != canonical:
            raise HeadlessConfigError([f"In-process toolkit {name!r} is an alias for {canonical!r}"])
        if name in grant:
            raise HeadlessConfigError([f"Duplicate in-process toolkit {name!r} for agent {agent!r}"])
        if toolkit.requires_connect:
            raise HeadlessConfigError([f"In-process toolkit {name!r} cannot use requires_connect"])
        if toolkit_worker_stand_ins(toolkit) is not None:
            raise HeadlessConfigError([f"In-process toolkit {name!r} cannot run in a worker"])
        grant[name] = toolkit
    return grant


def _local_extensions(
    agent: str,
    toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]],
    hooks: Sequence[HookCallback],
) -> _LocalExtensions:
    # The empty flat sequence is the default, not an explicit grant.
    assignments = toolkits if isinstance(toolkits, Mapping) else ({agent: toolkits} if toolkits else {})
    grants = {name: _toolkit_grant(name, values) for name, values in assignments.items()}
    hook_names: set[str] = set()
    callbacks = tuple(hooks)
    for callback in callbacks:
        metadata = get_hook_metadata(callback)
        if metadata is None or not inspect.iscoroutinefunction(callback):
            raise HeadlessConfigError(["In-process hooks must be async callbacks decorated with @hook"])
        if metadata.hook_name in hook_names:
            raise HeadlessConfigError([f"Duplicate in-process hook {metadata.hook_name!r}"])
        hook_names.add(metadata.hook_name)
    return _LocalExtensions(grants, callbacks)


def load_and_check_plugins(
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    local: _LocalExtensions,
    *,
    minimal: bool = False,
    workflow: bool = False,
) -> ConfigPlugins:
    try:
        plugins = load_headless_plugins(config, paths)
        # An additive generation can contain providers outside this invocation's configured roots.
        validate_memory_plugins(config, plugins.memory_factories())
        if local.toolkits or local.hooks:
            plugins = replace(plugins, local_toolkits=local.toolkits, local_hooks=local.hooks)
        tools = plugins.tools
    except (HeadlessPluginOwnershipError, ToolMetadataValidationError) as exc:
        raise HeadlessConfigError([str(exc)]) from exc
    except PluginValidationError as exc:
        raise HeadlessConfigError([f"Plugin validation failed: {exc}"]) from exc
    if problems := _agent_problems(config, paths, identity.agent_name, tools=tools):
        raise HeadlessConfigError(problems)
    _check_mode(config, paths, identity, tools, minimal=minimal, workflow=workflow)
    return plugins


type ValidatedConfig = tuple[Config, RuntimePaths, Path | None, ToolExecutionIdentity, _LocalExtensions]


def validated_config(
    config: Mapping[str, Any],
    *,
    agent: str,
    storage: str | Path,
    config_dir: str | Path | None,
    toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]],
    hooks: Sequence[HookCallback],
    workdir: str | Path | None,
    requester_id: str | None,
    minimal: bool,
    workflow: bool = False,
    session_id: str | None = None,
    team: bool = False,
    temporary_storage: bool = False,
    config_path: str | Path | None = None,
) -> ValidatedConfig:
    """Return the validated config, paths, and turn identity, or raise ``HeadlessConfigError``.

    The path tools open their base directory without following a link, so the workdir is the directory itself.
    """
    if minimal and workflow:
        raise HeadlessConfigError(["workflow=True cannot be combined with minimal=True; select minimal on agent nodes"])
    # The calling program owns the process's output, so MindRoom logs through its logging setup instead of stdout.
    use_library_logging()
    storage_path = Path(storage).expanduser()
    storage = storage_path if storage_path.is_symlink() and not storage_path.exists() else storage_path.resolve()
    config_dir = None if config_dir is None else Path(config_dir).expanduser().resolve()
    workdir = None if workdir is None else Path(workdir).expanduser().resolve()
    runtime_paths = resolve_runtime_paths(
        config_path=Path(config_path) if config_path is not None else (config_dir or storage) / "config.yaml",
        config_dir=config_dir,
        storage_path=storage,
    )
    if temporary_storage or _ISOLATE_SESSION_STORAGE.get():
        # Use the private root's default storage layout, without redirecting sessions to another volume.
        def without_session_storage(values: Mapping[str, str]) -> dict[str, str]:
            return {name: value for name, value in values.items() if name != SESSION_STORAGE_PATH_ENV}

        runtime_paths = replace(
            runtime_paths,
            process_env=without_session_storage(runtime_paths.process_env),
            env_file_values=without_session_storage(runtime_paths.env_file_values),
        )
    flat_team_grants = team and bool(toolkits) and not isinstance(toolkits, Mapping)
    local = _local_extensions(agent, toolkits, hooks)

    def scoped_extensions(candidate: Config) -> _LocalExtensions:
        if not flat_team_grants or agent not in candidate.teams:
            return local
        return replace(local, toolkits=dict.fromkeys(candidate.teams[agent].agents, local.toolkits[agent]))

    def overlay(candidate: Config, registry: ToolRegistry) -> ToolRegistry:
        return scoped_extensions(candidate)._overlay(candidate, registry)

    validated, tools, skipped = validate_config_with_runtime_tools(
        dict(config),
        runtime_paths,
        tolerate_plugin_load_errors=True,
        read_personal_agent_roster=False,
        tool_registry_overlay=overlay if any(local.toolkits.values()) else None,
    )
    local = scoped_extensions(validated)
    raise_if_required_plugin_skipped(validated, skipped)
    if problems := [
        f"In-process toolkit grant names unknown agent or team {name!r}"
        for name in local.toolkits
        if name not in validated.agents or name in validated.teams
    ]:
        raise HeadlessConfigError(problems)
    tools = mask_runtime_unavailable_tools(tools, runtime_paths)
    requester = requester_id if requester_id is not None else next(iter(validated.administrators), None)
    if problems := _problems(validated, runtime_paths, agent, requester, workdir, tools=tools, team=team):
        raise HeadlessConfigError(problems)
    assert requester is not None, "a missing requester is one of the problems"
    identity = build_tool_execution_identity(
        channel="headless",
        agent_name=agent,
        runtime_paths=runtime_paths,
        requester_id=requester,
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id=session_id or f"headless:{uuid4().hex}",
    )
    _check_mode(validated, runtime_paths, identity, tools, minimal=minimal, workflow=workflow)
    return validated, runtime_paths, workdir, identity, local


def validate_config(
    config: Mapping[str, Any],
    *,
    agent: str,
    storage: str | Path | None = None,
    config_dir: str | Path | None = None,
    toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]] = (),
    hooks: Sequence[HookCallback] = (),
    workdir: str | Path | None = None,
    requester_id: str | None = None,
    minimal: bool = False,
    workflow: bool = False,
) -> Config:
    """Validate a turn or (with ``workflow=True``) workflow config without starting any services.

    The returned config keeps its database settings even when validation uses a temporary directory.
    """
    with headless_storage(storage) as root:
        return validated_config(
            config,
            agent=agent,
            storage=root,
            config_dir=config_dir,
            toolkits=toolkits,
            hooks=hooks,
            workdir=workdir,
            requester_id=requester_id,
            minimal=minimal,
            workflow=workflow,
            temporary_storage=storage is None,
        )[0]
