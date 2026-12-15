"""The toolkits one agent may use and where each one runs, resolved once from its config and the runtime."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING

from mindroom.ai_policy import agent_ai_policy_scope, check_tool_allowed
from mindroom.config.models import EffectiveToolConfig
from mindroom.config.resolution import agent_policy, agent_tool_facts, expanded_tool_names
from mindroom.constants import MAX_DELEGATION_DEPTH
from mindroom.runtime_env_policy import SANDBOX_RUNTIME_ENV_BY_KEY
from mindroom.tool_system.declarations import is_ai_service_tool
from mindroom.tool_system.filters import apify_actor_ids, apify_actor_name, composio_action_name, tool_name_allowed
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.settings import (
    offered_functions,
    pop_implicit_toolkit_filters,
    resolve_tool_settings,
    validate_authored_tool_entry_overrides,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from mindroom.config.main import Config
    from mindroom.config.resolution import AgentToolFacts
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.authoring import Toolkit
    from mindroom.tool_system.declarations import ToolMetadata
    from mindroom.tool_system.placement import ToolPlacement
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, ToolExecutionIdentity

__all__ = ["AgentTools", "offered_without_room", "resolve_agent_tools", "room_turn_offers", "turn_keeps_room_tools"]

# The functions of a toolkit that needs a room which work without one, all a turn without a room offers of it.
_ROOMLESS_FUNCTIONS = {"attachments": frozenset({"view_file"})}

type _NameBound = tuple[frozenset[str] | None, frozenset[str]]


def turn_keeps_room_tools(execution_identity: ToolExecutionIdentity | None) -> bool:
    """Return whether a turn under ``execution_identity`` keeps room-context toolkits.

    A build without an identity keeps them, and a turn without a room offers only their functions that need none.
    """
    return execution_identity is None or execution_identity.room_id is not None


def _expanded_entry(entry: EffectiveToolConfig, tool_name: str) -> EffectiveToolConfig:
    return replace(
        entry,
        name=tool_name,
        tool_config_overrides=dict(entry.tool_config_overrides) if tool_name == entry.name else {},
        authored_name=entry.name,
    )


@dataclass(frozen=True)
class AgentTools:
    """The toolkits one agent may use and where each one runs.

    ``facts`` are what the agent's config decides: its authored entries, the toolkits its settings add, the ones they
    disable, and its worker tools. ``tools`` is the registry of what this runtime can build for the config, so it
    decides which authored toolkits are available. The turn decides the rest through ``candidates``: delegation depth,
    room, which deferred toolkits attach, and portable tool search. The runtime's ``ToolPlacement`` decides where each
    one runs.
    """

    config: Config
    facts: AgentToolFacts
    tools: ToolRegistry

    @property
    def agent_name(self) -> str:
        """The agent these toolkits belong to."""
        return self.facts.agent_name

    @property
    def local_toolkits(self) -> Mapping[str, Toolkit]:
        """Return the borrowed instances granted to this agent, not to other agents sharing their names."""
        return self.tools.local_toolkits.get(self.agent_name, {})

    @cached_property
    def _implicit_local_names(self) -> tuple[str, ...]:
        return tuple(name for name in self.local_toolkits if name not in self.facts.tool_names)

    def runs_in_worker(self, tool_name: str, placement: ToolPlacement) -> bool:
        """Return whether this agent's calls of ``tool_name`` run in a worker under ``placement``.

        Toolkits MindRoom builds in this process without a registry factory, such as memory or delegation, never do.
        """
        metadata = self.tools.get(tool_name)
        if metadata is not None and metadata.factory is None and tool_name not in self.local_toolkits:
            return False
        return placement.runs_in_worker(tool_name, self.facts.worker_tools)

    def workspace_in_worker(self, tool_names: Iterable[str], placement: ToolPlacement) -> bool:
        """Return whether any of ``tool_names`` that work on workspace paths runs in a worker, where attachments go."""
        return any(
            (metadata := self.tools.get(name)) is not None
            and metadata.consumes_workspace_paths
            and self.runs_in_worker(name, placement)
            for name in tool_names
        )

    @property
    def tool_names(self) -> tuple[str, ...]:
        """Every available toolkit the agent's entries name, presets and implied toolkits expanded, initial and deferred.

        Unavailable or AI-policy-blocked toolkits stay authored but are not offered.
        """
        return tuple(name for name in (*self.facts.tool_names, *self._implicit_local_names) if self._available(name))

    def _available(self, name: str) -> bool:
        if not self.tools.available(name):
            return False
        if self.tools.local_toolkits and name in self.tools.local_tool_names and name not in self.local_toolkits:
            return False
        if not is_ai_service_tool(name, self.tools.get(name)):
            return True
        with agent_ai_policy_scope(self.config, self.facts.agent_name):
            return (
                check_tool_allowed(
                    self.config.ai_policy,
                    name,
                    is_ai_service=True,
                    site="agent_tools",
                    consequence="omitted",
                )
                is None
            )

    def _owner_precedence(self, entry: EffectiveToolConfig) -> tuple[int, int, int]:
        directly_authored = entry.name == (entry.authored_name or entry.name)
        authored_from_individual_tool = not self.config.is_tool_preset(entry.authored_name or entry.name)
        return (int(directly_authored), int(authored_from_individual_tool), -entry.authored_order)

    def _available_authored(self) -> tuple[EffectiveToolConfig, ...]:
        """Return the authored entries that name a preset or a tool available here."""
        return (
            *(
                entry
                for entry in self.facts.authored
                if self.config.is_tool_preset(entry.name) or self._available(entry.name)
            ),
            *(EffectiveToolConfig(name, {}) for name in self._implicit_local_names if self._available(name)),
        )

    def _visible_authored(self, attached: set[str]) -> list[EffectiveToolConfig]:
        visible: dict[str, EffectiveToolConfig] = {}
        hidden_deferred: dict[str, EffectiveToolConfig] = {}
        for authored in self._available_authored():
            owners = visible if not authored.defer or authored.name in attached else hidden_deferred
            for tool_name in expanded_tool_names(self.config, [authored.name], self.facts.disabled):
                if not self._available(tool_name):
                    continue
                expanded = _expanded_entry(authored, tool_name)
                current = owners.get(tool_name)
                if current is None or self._owner_precedence(expanded) > self._owner_precedence(current):
                    owners[tool_name] = expanded
        resolved: list[EffectiveToolConfig] = []
        for tool_name in self.tool_names:
            entry = visible.get(tool_name)
            if entry is None:
                continue
            hidden = hidden_deferred.get(tool_name)
            # An unattached deferred owner that outranks an eager one keeps the toolkit off until it attaches.
            if (
                hidden is not None
                and not entry.defer
                and self._owner_precedence(hidden) > self._owner_precedence(entry)
            ):
                continue
            resolved.append(entry)
        return resolved

    def candidates(
        self,
        *,
        depth: int = 0,
        room_tools: bool = True,
        headless_workflow: bool = False,
        deferred: Iterable[str] | None = None,
        portable_search: bool = False,
    ) -> tuple[EffectiveToolConfig, ...]:
        """Return the toolkits a turn may build, in the order it builds them.

        ``deferred`` limits which authored deferred toolkits attach, and None attaches all of them; deferred toolkits
        marked ``initial`` always attach. ``room_tools`` keeps the toolkits that need a room, and ``portable_search``
        adds the deferred-tool search when a toolkit defers to tool search. ``headless_workflow`` admits a granted
        workflow toolkit when an invocation can host it inline.
        Which candidates a build actually offers also depends on filters and construction, which the build owns.
        """
        deferred_entries = [entry for entry in self._available_authored() if entry.defer]
        deferred_names = {entry.name for entry in deferred_entries}
        requested = deferred_names if deferred is None else set(deferred)
        attached = {
            entry.name
            for entry in deferred_entries
            if (entry.initial or entry.name in requested) and not self.facts.scope_incompatible.get(entry.name)
        }
        entries = [
            replace(
                entry,
                tool_config_overrides=validate_authored_tool_entry_overrides(
                    entry.name,
                    dict(entry.tool_config_overrides),
                    tool_metadata=self.tools.entries,
                ),
            )
            for entry in self._visible_authored(attached)
        ]
        injected = list(self.facts.injected)
        if portable_search and any(entry.defer is True for entry in deferred_entries):
            injected.append("dynamic_tools")
        names = [entry.name for entry in entries]
        for tool_name in injected:
            if tool_name in names or tool_name in deferred_names:
                continue
            entries.append(
                EffectiveToolConfig(
                    name=tool_name,
                    tool_config_overrides={},
                    authored_order=len(entries),
                    authored_name=tool_name,
                ),
            )
            names.append(tool_name)
        return tuple(
            entry
            for entry in entries
            if (entry.name != "delegate" or depth < MAX_DELEGATION_DEPTH)
            and (room_tools or not self._needs_room(entry.name) or (headless_workflow and entry.name == "workflow"))
        )

    def deferred_shell_uses_private_scratch(
        self,
        entry: EffectiveToolConfig,
        paths: RuntimePaths,
        target: ResolvedWorkerTarget | None,
    ) -> bool:
        """Resolve the local sandbox mode of a shell not yet built for the agent CLI."""
        if paths.env_flag(SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"]):
            return False
        allowed = self.config.get_worker_grantable_credentials() if target and target.worker_scope else None
        try:
            settings = resolve_tool_settings(
                entry.name,
                paths,
                tools=self.tools,
                worker_target=target,
                allowed_shared_services=allowed,
                tool_config_overrides=entry.tool_config_overrides,
            )
        except ValueError:
            return False
        return settings.values.get("local_sandbox", "off") == "off"

    def functions_for(
        self,
        entry: EffectiveToolConfig,
        paths: RuntimePaths,
        target: ResolvedWorkerTarget | None,
        *,
        validate_filters: bool = False,
    ) -> tuple[frozenset[str] | None, bool]:
        """Preview configured functions and workspace writes."""
        metadata = self.tools.entries[entry.name]
        available = self._local_function_names(entry.name)
        settings = self._settings(entry, paths, target)
        runs_in_worker = entry.name == "shell" and (
            paths.env_flag(SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"])
            or self.runs_in_worker(entry.name, tool_placement(paths, self.tools))
        )
        return offered_functions(
            metadata,
            settings,
            available_functions=available,
            validate_filters=validate_filters,
            runs_in_worker=runs_in_worker,
        )

    def function_name_bound(
        self,
        entry: EffectiveToolConfig,
        paths: RuntimePaths,
        target: ResolvedWorkerTarget | None,
        *,
        requested_name: str | None = None,
    ) -> _NameBound:
        """Bound the names of a validated candidate, or return None and enforced exclusions if opaque."""
        if self.config.is_tool_preset(entry.name):
            return frozenset(), frozenset()
        metadata = self.tools.entries[entry.name]
        declared = self._local_function_names(entry.name)
        if declared is None and metadata.mcp_server_id is None and entry.name not in {"apify", "composio"}:
            declared = metadata.function_names or None
        if requested_name is not None and declared is not None and requested_name not in declared:
            return frozenset(), frozenset()
        try:
            return _configured_name_bound(metadata, self._settings(entry, paths, target), target, declared)
        except (OSError, ValueError, TypeError):
            if metadata.factory is not None and metadata.supports_toolkit_filters and metadata.mcp_server_id is None:
                # Keep validated authored exclusions without deriving names from incomplete settings.
                exclude = entry.tool_config_overrides.get("exclude_tools")
                if isinstance(exclude, list):
                    return _filtered_name_bound(metadata, {"exclude_tools": exclude}, declared)
            return None if declared is None else frozenset(declared), frozenset()

    def _local_function_names(self, name: str) -> tuple[str, ...] | None:
        if (toolkit := self.local_toolkits.get(name)) is None:
            return None
        # Keep schema adaptation off the config-validation import path.
        from mindroom.tool_system.toolkits import toolkit_function_names  # noqa: PLC0415

        return toolkit_function_names(toolkit)

    def _settings(
        self,
        entry: EffectiveToolConfig,
        paths: RuntimePaths,
        target: ResolvedWorkerTarget | None,
    ) -> dict[str, object]:
        return resolve_tool_settings(
            entry.name,
            paths,
            tools=self.tools,
            worker_target=target,
            allowed_shared_services=(
                self.config.get_worker_grantable_credentials()
                if target is not None and target.worker_scope is not None
                else None
            ),
            tool_config_overrides=entry.tool_config_overrides,
        ).values

    def explicit_include_tools(
        self,
        entry: EffectiveToolConfig,
        paths: RuntimePaths,
        target: ResolvedWorkerTarget,
    ) -> frozenset[str]:
        """Return function names explicitly listed in ``entry``'s effective ``include_tools`` (saved + authored)."""
        from mindroom.credentials.manager import get_runtime_credentials_manager  # noqa: PLC0415

        allowed = self.config.get_worker_grantable_credentials() if target.worker_scope is not None else None
        try:
            settings = resolve_tool_settings(
                entry.name,
                paths,
                tools=self.tools,
                credentials_manager=get_runtime_credentials_manager(paths),
                worker_target=target,
                allowed_shared_services=allowed,
                tool_config_overrides=entry.tool_config_overrides,
            )
            raw = settings.values.get("include_tools")
        except (OSError, ValueError, TypeError):
            raw = entry.tool_config_overrides.get("include_tools")
        if isinstance(raw, str):
            return frozenset(name.strip() for name in raw.replace("\n", ",").split(",") if name.strip())
        if isinstance(raw, list | tuple | set | frozenset):
            return frozenset(name.strip() for name in raw if isinstance(name, str) and name.strip())
        return frozenset()

    def toolkit_names(self, candidates: Iterable[EffectiveToolConfig]) -> list[str]:
        """Return the toolkits ``candidates`` name for the agent CLI and subagent tool lists; a preset has no functions."""
        return [entry.name for entry in candidates if not self.config.is_tool_preset(entry.name)]

    def _needs_room(self, tool_name: str) -> bool:
        metadata = self.tools.get(tool_name)
        return metadata is not None and metadata.requires_room_context and tool_name not in _ROOMLESS_FUNCTIONS


def _configured_name_bound(
    metadata: ToolMetadata,
    settings: dict[str, object],
    target: ResolvedWorkerTarget | None,
    names: tuple[str, ...] | None,
) -> _NameBound:
    # Keep runtime imports out of the slim config path.
    if metadata.mcp_server_id is not None:
        from mindroom.mcp.registry import published_mcp_function_names  # noqa: PLC0415

        return published_mcp_function_names(metadata, settings, target), frozenset()
    if metadata.name == "apify":
        names = tuple(apify_actor_name(actor) for actor in apify_actor_ids(settings.get("actors")))
    elif metadata.name == "composio":
        actions = settings.get("actions")
        actions = actions if isinstance(actions, list) else ()
        names = tuple(composio_action_name(action) for action in actions if isinstance(action, str))
    return _filtered_name_bound(metadata, settings, names)


def _filtered_name_bound(
    metadata: ToolMetadata,
    settings: dict[str, object],
    names: tuple[str, ...] | None,
) -> _NameBound:
    # Only enforced filters can remove possible names, not predictions of constructor switches.
    include, exclude = pop_implicit_toolkit_filters(metadata, settings)
    candidates = include if names is None else names
    if candidates is None:
        return None, frozenset(exclude or ())
    allowed = (name for name in candidates if tool_name_allowed(name, include=include, exclude=exclude))
    return frozenset(allowed), frozenset()


def offered_without_room(tool_name: str, function_name: str) -> bool:
    """Return whether a turn without a room offers ``function_name`` of a candidate toolkit ``tool_name`` builds."""
    functions = _ROOMLESS_FUNCTIONS.get(tool_name)
    return functions is None or function_name in functions


def room_turn_offers(config: Config, agent_name: str, tool_name: str, *, include_code_mode_only: bool = True) -> bool:
    """Return whether a room turn can offer the built-in ``tool_name``.

    Invalid tool settings offer nothing. Set ``include_code_mode_only`` to False to ignore Code Mode-only candidates.
    """
    try:
        candidates = resolve_agent_tools(config, agent_name, builtin_tool_registry()).candidates()
    except ValueError:
        return False
    return any(
        entry.name == tool_name and (include_code_mode_only or entry.defer != "code_mode") for entry in candidates
    )


def resolve_agent_tools(config: Config, agent_name: str, tools: ToolRegistry) -> AgentTools:
    """Return the toolkits ``agent_name`` may use among the ``tools`` this runtime can build for ``config``."""
    return AgentTools(
        config=config,
        facts=agent_tool_facts(config, agent_name, policy=agent_policy(config, agent_name)),
        tools=tools,
    )
