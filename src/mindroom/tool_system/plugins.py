"""Plugin loading: the one plugin generation a process publishes, and each config's view of it.

A process publishes one ``PluginGeneration``: the module instances, tools, hooks, commands, automations, skill directories, OAuth
callbacks, and HTTP routes of the plugins it loaded. An operation captures ``config_plugins(config, runtime_paths)``
once and reads every plugin fact it needs from that value, so a publication during the operation never mixes two
generations.
"""

from __future__ import annotations

import asyncio
import inspect
import itertools
import os
import sys
import threading
import tokenize
import weakref
from contextlib import contextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Never, cast

from mindroom.asgi_scope import ROUTE_TEMPLATE_SCOPE_KEY
from mindroom.automations.registry import iter_module_automations
from mindroom.command_registry import BUILTIN_COMMAND_REGISTRY, CommandRegistry, iter_module_commands
from mindroom.config.plugin import PluginEntryConfig  # noqa: TC001
from mindroom.config.resolution import memory_plugin_selectors
from mindroom.egress_broker.env import egress_tool_unavailable
from mindroom.file_watcher import tree_snapshot
from mindroom.hooks.decorators import iter_module_hooks
from mindroom.hooks.registry import HookRegistry
from mindroom.logging_config import get_logger
from mindroom.tool_system import plugin_imports
from mindroom.tool_system.plugin_identity import plugin_state_root
from mindroom.tool_system.plugin_imports import PluginValidationError, SkippedPlugin
from mindroom.tool_system.registry import (
    CANDIDATE_PLUGIN_MODULE_PREFIX,
    PLUGIN_MODULE_PREFIX,
    ToolMetadataValidationError,
    ToolRegistry,
    compose_tool_registry,
    plugin_module_registrations,
)
from mindroom.tool_system.registry import factory_origin as tool_factory_origin

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Hashable, Iterable, Iterator, Mapping, Sequence
    from types import ModuleType

    from fastapi._form_limits import _FormLimits
    from fastapi.routing import RouteContext
    from starlette.datastructures import URLPath
    from starlette.requests import HTTPConnection
    from starlette.routing import BaseRoute
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

    from mindroom.automations.registry import CheckFn
    from mindroom.command_registry import RegisteredPluginCommand
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.types import HookCallback
    from mindroom.llm.provider import ModelIdentity
    from mindroom.mcp.config import MCPServerConfig
    from mindroom.memory.contracts import MemoryProvider
    from mindroom.memory.runtime import MemoryRuntime
    from mindroom.oauth.providers import OAuthProvider
    from mindroom.plugin_lifecycle import PluginLifespan
    from mindroom.providers.pipeline.wrapped import ModelStage
    from mindroom.tool_system.declarations import ToolMetadata
    from mindroom.tool_system.registry import ToolkitGrants

__all__ = [
    "PLUGIN_NAME_SCOPE_KEY",
    "ConfigPlugins",
    "HeadlessPluginOwnershipError",
    "MemoryFactory",
    "PluginGeneration",
    "PluginInactiveError",
    "PluginReloadResult",
    "PluginRoutesApp",
    "StageBinding",
    "candidate_tool_registry",
    "config_plugins",
    "dispose_plugins",
    "get_configured_plugin_roots",
    "load_headless_plugins",
    "mask_runtime_unavailable_tools",
    "model_stage_binding",
    "plugin_process_state",
    "preload_plugins",
    "prepare_plugins",
    "publish_plugins",
    "raise_if_required_plugin_skipped",
    "refresh_plugins",
    "release_plugins",
    "staged_plugins",
    "validate_memory_plugins",
    "with_toolkit_grants",
    "worker_preload_plugin_paths",
]

logger = get_logger(__name__)

_CONFIGURED_PLUGIN_ROOT_CACHE_MAX_SIZE = 128
# Guards the canonical plugin modules in sys.modules, the module cache, the root packages, and the published generation.
_PLUGIN_LOCK = threading.RLock()
_CANDIDATE_NAMESPACES = itertools.count()
_EMPTY_HOOKS = HookRegistry.empty()

type MemoryFactory = Callable[[dict[str, Any], RuntimePaths], Awaitable[MemoryProvider]]
type _ModelBinder = Callable[[str, str, ModelIdentity], ModelStage | None]
type _ModelStageFactory = Callable[[dict[str, Any], Path], _ModelBinder]
type _StageKey = tuple[Path, Path, str, Path, object, tuple[tuple[Path, float], ...]]
type StageBinding = tuple[_StageKey, _ModelBinder]
type _HookKey = tuple[tuple[Path, int, Hashable], ...]


def _hook_cache_key(configured: Sequence[_ConfiguredPlugin]) -> _HookKey | None:
    """Key loaded roots and compilation inputs; arbitrary in-process objects need not be internable."""
    key = []
    for plugin in configured:
        if plugin.loaded is None:
            continue
        inputs = plugin.entry_config.hook_inputs_key()
        if inputs is None:
            return None
        key.append((plugin.loaded.root, plugin.plugin_order, inputs))
    return tuple(key)


class _ConfiguredPluginRootCacheKey(NamedTuple):
    plugin_entries: tuple[tuple[str, bool], ...]
    config_path: str
    config_dir: str
    storage_root: str
    sys_path: tuple[str, ...]


_CONFIGURED_PLUGIN_ROOT_CACHE: dict[_ConfiguredPluginRootCacheKey, tuple[Path, ...]] = {}


@dataclass(frozen=True, eq=False)
class _LoadedPlugin:
    """One plugin a generation loaded: what its modules registered and discovered."""

    name: str
    # The plugin API version it needs, as its manifest states it.
    mindroom_plugin_api: str | None
    root: Path
    skill_dirs: tuple[Path, ...]
    # The content-key and event-type prefixes its manifest reserves from agent tools.
    reserved_namespaces: tuple[str, ...]
    # The tools, hooks, and OAuth modules' paths and mtimes as the load began, so validation and worker refreshes know
    # when the source changed; candidate validation never imports a routes, origin, or lifecycle module, so it leaves
    # them out.
    source: tuple[tuple[Path, float], ...]
    tools: Mapping[str, ToolMetadata]
    discovered_hooks: tuple[HookCallback, ...]
    discovered_automations: tuple[CheckFn, ...]
    discovered_commands: tuple[RegisteredPluginCommand, ...]
    oauth_callback: Callable[..., object] | None
    # Whether the plugin was loaded in primary mode, even if it declares no primary-only modules.
    primary_modules: bool
    # A headless load must notice changes even if the memory module shares another entry point's file.
    memory_modules: bool
    memory_source: tuple[tuple[Path, float], ...]
    memory_factory: MemoryFactory | None
    model_factory: _ModelStageFactory | None
    # The plugin's router as an app of its own, built by staged loads (the primary's and the CLI checks'); worker loads
    # never import a routes module.
    routes_app: PluginRoutesApp | None
    # Why a staged load serves no routes from the plugin's routes module, which leaves its tools and hooks loaded.
    routes_error: plugin_imports.PluginValidationError | None
    # The lifecycle module's ``lifespan``, imported by staged loads like the routes module; only the primary runs it.
    lifespan: PluginLifespan | None
    # Why a staged load found no ``lifespan`` in the plugin's lifecycle module, which leaves the rest of it loaded.
    lifespan_error: plugin_imports.PluginValidationError | None
    # The origin module's router as an app of its own, built by staged loads like the routes app, and its optional
    # ``serves(label)``.
    origin_app: PluginRoutesApp | None
    origin_serves: Callable[[str], Awaitable[object]] | None
    # Why a staged load serves no origins from the plugin's origin module, which leaves the rest of it loaded.
    origin_error: plugin_imports.PluginValidationError | None


@dataclass(frozen=True, eq=False)
class PluginGeneration:
    """The plugins one load produced: each one's registrations and module instances, and the plugins it skipped."""

    plugins: Mapping[Path, _LoadedPlugin] = field(default_factory=lambda: MappingProxyType({}))
    skipped: tuple[SkippedPlugin, ...] = ()
    # Every canonical plugin module the load left in sys.modules, and the module cache entries it built.
    modules: Mapping[str, ModuleType] = field(default_factory=lambda: MappingProxyType({}))
    module_cache: Mapping[str, plugin_imports.ModuleCacheEntry] = field(default_factory=lambda: MappingProxyType({}))
    primary_owned: bool = False
    memory: MemoryRuntime | None = field(default=None, repr=False)
    model_stage: StageBinding | None = field(default=None, repr=False)
    # Worker snapshots extend the primary publication without taking over its ownership.
    _primary_publication: PluginGeneration | None = field(default=None, repr=False, kw_only=True)
    _hooks: weakref.WeakValueDictionary[_HookKey, HookRegistry] = field(
        default_factory=weakref.WeakValueDictionary,
        repr=False,
    )
    _hooks_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def primary_publication(self) -> PluginGeneration | None:
        """Return the primary publication this snapshot belongs to, if any."""
        return (self._primary_publication or self) if self.primary_owned else None

    def _hook_registry(self, configured: Sequence[_ConfiguredPlugin]) -> HookRegistry:
        """Share hook snapshots while live views hold them, by resolved roots and compilation inputs.

        Hook contexts tell whether their registry is still live by identity.
        """
        loaded = [plugin for plugin in configured if plugin.loaded is not None]
        if not loaded:
            return _EMPTY_HOOKS
        key = _hook_cache_key(loaded)
        if key is None:
            return HookRegistry.from_plugins(loaded)
        with self._hooks_lock:
            registry = self._hooks.get(key)
            if registry is None:
                registry = HookRegistry.from_plugins(loaded)
                self._hooks[key] = registry
            return registry


@dataclass(frozen=True, slots=True)
class PluginReloadResult:
    """What one plugin publication made live."""

    active_plugin_names: tuple[str, ...]
    cancelled_task_count: int
    skipped: tuple[SkippedPlugin, ...] = ()


@dataclass(frozen=True, eq=False)
class _ConfiguredPlugin:
    """One enabled plugin entry of a config, matched with what a generation loaded for its root."""

    entry_config: PluginEntryConfig
    plugin_order: int
    root: Path | None
    loaded: _LoadedPlugin | None

    @property
    def name(self) -> str:
        assert self.loaded is not None
        return self.loaded.name

    @property
    def discovered_hooks(self) -> tuple[HookCallback, ...]:
        return self.loaded.discovered_hooks if self.loaded is not None else ()

    @property
    def discovered_automations(self) -> tuple[CheckFn, ...]:
        return self.loaded.discovered_automations if self.loaded is not None else ()


_PUBLISHED = PluginGeneration()

# Each plugin's ``PluginLifecycle.process_state`` by plugin name, kept for the process, so it outlives reloads.
_PROCESS_STATE: dict[str, dict[str, Any]] = {}
# The package name a plugin load imported the plugin's root under, such as ``demo_pkg`` for ``demo_pkg.helpers``, with
# that root. The modules under it, whenever imported, are the plugin's modules too, so its next load imports them again.
_ROOT_PACKAGES: dict[str, Path] = {}

# The scope key naming the plugin whose routes serve a request: ``mindroom.api.plugin_routes`` and
# ``mindroom.api.plugin_origins`` set it, and ``mindroom.plugin_http``'s helpers read it.
PLUGIN_NAME_SCOPE_KEY = "mindroom.plugin_name"


class PluginInactiveError(RuntimeError):
    """A plugin's context was used while the current config does not load the plugin; plugin routes answer 503."""

    def __init__(self, plugin_name: str) -> None:
        super().__init__(f"Plugin {plugin_name!r} is not active: the current config does not load it.")


class HeadlessPluginOwnershipError(PluginValidationError):
    """Headless tried to run enabled plugins while a primary daemon owns this process's plugins."""


@dataclass(frozen=True, eq=False)
class ConfigPlugins:
    """One config's view of one plugin generation: everything an operation needs from plugins, from that generation.

    A configured plugin the generation did not load contributes only unavailable tools, which it declares in its
    source; composing never executes plugin code.
    """

    generation: PluginGeneration
    runtime_paths: RuntimePaths
    plugin_entries: tuple[PluginEntryConfig, ...]
    mcp_servers: Mapping[str, MCPServerConfig]
    local_toolkits: ToolkitGrants = field(default_factory=lambda: MappingProxyType({}), repr=False)
    local_hooks: tuple[HookCallback, ...] = field(default=(), repr=False)

    @classmethod
    def of(cls, generation: PluginGeneration, config: Config, runtime_paths: RuntimePaths) -> ConfigPlugins:
        """Return ``config``'s view of ``generation``."""
        return cls(generation, runtime_paths, tuple(config.plugins), MappingProxyType(dict(config.mcp_servers)))

    def for_config(self, config: Config, runtime_paths: RuntimePaths) -> ConfigPlugins:
        """Apply another config within the same invocation, retaining its in-process grants and callbacks."""
        return replace(
            self,
            runtime_paths=runtime_paths,
            plugin_entries=tuple(config.plugins),
            mcp_servers=MappingProxyType(dict(config.mcp_servers)),
        )

    @cached_property
    def _configured(self) -> tuple[_ConfiguredPlugin, ...]:
        configured: list[_ConfiguredPlugin] = []
        seen_roots: set[Path] = set()
        for plugin_order, entry in enumerate(self.plugin_entries):
            if not entry.enabled:
                continue
            try:
                root = plugin_imports.resolve_plugin_root(entry.path, self.runtime_paths)
            except plugin_imports.PluginValidationError:
                configured.append(_ConfiguredPlugin(entry, plugin_order, None, None))
                continue
            if root in seen_roots:
                continue
            seen_roots.add(root)
            configured.append(_ConfiguredPlugin(entry, plugin_order, root, self.generation.plugins.get(root)))
        return tuple(configured)

    @cached_property
    def commands(self) -> CommandRegistry:
        """Return the command catalog for the plugins this config actually loaded."""
        loaded = self.loaded_plugins
        return _compile_commands(loaded) if loaded else BUILTIN_COMMAND_REGISTRY

    @cached_property
    def tools(self) -> ToolRegistry:
        """Return the built-ins, the tools of the configured plugins the generation loaded, and the MCP tools."""
        plugin_tools: dict[str, ToolMetadata] = {}
        unavailable: dict[str, ToolMetadata] = {}
        unresolved: set[str] = set()
        for plugin in self._configured:
            if plugin.loaded is not None:
                plugin_tools.update(plugin.loaded.tools)
                continue
            declared, unresolved_source = _declared_plugin_tools(plugin)
            unavailable.update(declared)
            if unresolved_source is not None:
                unresolved.add(unresolved_source)
        registry = compose_tool_registry(
            plugin_tools,
            _mcp_tool_entries(self.mcp_servers),
            unavailable=unavailable,
            unresolved_plugin_sources=frozenset(unresolved),
        )
        return with_toolkit_grants(
            mask_runtime_unavailable_tools(registry, self.runtime_paths),
            self.local_toolkits,
            self.mcp_servers,
        )

    @cached_property
    def hooks(self) -> HookRegistry:
        """Return the hooks of the configured plugins, with the config's plugin settings and hook overrides."""
        return self.generation._hook_registry(self._configured).with_callbacks(self.local_hooks)

    @cached_property
    def skill_roots(self) -> tuple[Path, ...]:
        """Return the skill directories of the configured plugins the generation loaded."""
        return tuple(
            dict.fromkeys(
                skill_dir
                for plugin in self._configured
                if plugin.loaded is not None
                for skill_dir in plugin.loaded.skill_dirs
            ),
        )

    @cached_property
    def reserved_namespaces(self) -> tuple[str, ...]:
        """Return the content-key and event-type prefixes reserved by the configured plugins the generation loaded."""
        return tuple(namespace for plugin in self.loaded_plugins for namespace in plugin.reserved_namespaces)

    def reserved_namespaces_except(self, plugin_name: str | None) -> tuple[str, ...]:
        """Return namespaces the sending plugin does not own, including narrower ones another plugin owns."""
        own = {
            namespace
            for plugin in self.loaded_plugins
            if plugin.name == plugin_name
            for namespace in plugin.reserved_namespaces
        }
        return tuple(namespace for namespace in self.reserved_namespaces if namespace not in own)

    @cached_property
    def oauth_providers(self) -> Mapping[str, OAuthProvider]:
        """Return the built-in, MCP, and configured plugins' OAuth providers; a plugin whose callback fails is skipped."""
        # Deferred: the OAuth registry imports every provider family, which the plugin loader must not load.
        from mindroom.oauth.registry import oauth_provider_registry  # noqa: PLC0415

        return MappingProxyType(oauth_provider_registry(self))

    def memory_factories(self) -> dict[str, tuple[PluginEntryConfig, MemoryFactory]]:
        """Return enabled providers and their settings in this config's order, not the process's."""
        return {
            loaded.name: (plugin.entry_config, loaded.memory_factory)
            for plugin in self._configured
            if (loaded := plugin.loaded) is not None and loaded.memory_factory is not None
        }

    def plugin_oauth_callbacks(self) -> tuple[tuple[Path, PluginEntryConfig, Callable[..., object]], ...]:
        """Return the OAuth callback of each configured plugin the generation loaded, with its root and entry."""
        return tuple(
            (plugin.loaded.root, plugin.entry_config, plugin.loaded.oauth_callback)
            for plugin in self._configured
            if plugin.loaded is not None and plugin.loaded.oauth_callback is not None
        )

    @property
    def loaded_plugins(self) -> tuple[_LoadedPlugin, ...]:
        """Return the configured plugins the generation loaded, in config order."""
        return tuple(plugin.loaded for plugin in self._configured if plugin.loaded is not None)

    def plugin_entry(self, plugin_name: str) -> PluginEntryConfig | None:
        """Return the config entry of the loaded plugin ``plugin_name``, or None when this config does not load it."""
        for plugin in self._configured:
            if plugin.loaded is not None and plugin.loaded.name == plugin_name:
                return plugin.entry_config
        return None

    def plugin_tool_source(
        self,
        tool_name: str,
        factory_origin: list[str] | None,
    ) -> tuple[Path, ToolMetadata] | None:
        """Return the loaded plugin root and metadata supplying ``tool_name`` with ``factory_origin``."""
        if factory_origin is None:
            return None
        for plugin in self._configured:
            if plugin.loaded is None:
                continue
            metadata = plugin.loaded.tools.get(tool_name)
            if (
                metadata is not None
                and (origin := tool_factory_origin(metadata.factory)) is not None
                and list(origin) == factory_origin
            ):
                return plugin.loaded.root, metadata
        return None

    def has_unloaded_plugin_root(self, root: Path) -> bool:
        """Return whether ``root`` is an enabled configured plugin that did not load in this generation."""
        return any(plugin.root == root and plugin.loaded is None for plugin in self._configured)


class _CachedConfigPlugins(NamedTuple):
    config: weakref.ref[Config]
    plugins: ConfigPlugins


# The latest view per live config object; older views live as long as the operations that captured them.
_CONFIG_PLUGINS: dict[int, _CachedConfigPlugins] = {}
# Reentrant: the cyclic collector can free a config, and so run its finalizer, inside an allocation on the thread
# that holds the lock; the finalizer drops only its own config's entry.
_CONFIG_PLUGINS_LOCK = threading.RLock()


def _forget_config_plugins(config_id: int, config_ref: weakref.ref[Config]) -> None:
    with _CONFIG_PLUGINS_LOCK:
        cached = _CONFIG_PLUGINS.get(config_id)
        if cached is not None and cached.config is config_ref:
            del _CONFIG_PLUGINS[config_id]


def model_stage_binding(config: Config, paths: RuntimePaths) -> StageBinding | None:
    """Return the stage prepared for this invocation or the primary publication for these paths."""
    binding = config._headless_model_stage if config._headless_model_stage is not None else _PUBLISHED.model_stage
    if isinstance(binding, tuple) and binding[0][:2] == (paths.config_path, paths.storage_root):
        return cast("StageBinding", binding)
    return None


def config_plugins(config: Config, runtime_paths: RuntimePaths) -> ConfigPlugins:
    """Capture the published plugin generation once and return ``config``'s view of it."""
    generation = _PUBLISHED
    config_id = id(config)
    with _CONFIG_PLUGINS_LOCK:
        cached = _CONFIG_PLUGINS.get(config_id)
        if cached is not None and cached.config() is not config:
            # The object this id named is gone; its finalizer has not run yet.
            cached = None
        if (
            cached is not None
            and cached.plugins.generation is generation
            and cached.plugins.runtime_paths == runtime_paths
        ):
            return cached.plugins
        plugins = ConfigPlugins.of(generation, config, runtime_paths)
        if cached is None:
            config_ref = weakref.ref(config)
            weakref.finalize(config, _forget_config_plugins, config_id, config_ref)
        else:
            config_ref = cached.config
        _CONFIG_PLUGINS[config_id] = _CachedConfigPlugins(config_ref, plugins)
        return plugins


def _declared_plugin_tools(plugin: _ConfiguredPlugin) -> tuple[dict[str, ToolMetadata], str | None]:
    """Return the tools an unloaded plugin's source declares, and the source whose tool names may be incomplete."""
    if plugin.root is None:
        return {}, plugin.entry_config.path
    try:
        base = plugin_imports.load_plugin_base(plugin.root)
    except plugin_imports.PluginValidationError:
        return {}, plugin.entry_config.path
    return _declared_tools(base), base.name if base.tools_module_path is not None else None


def _declared_tools(plugin: plugin_imports.PluginBase) -> dict[str, ToolMetadata]:
    declared: dict[str, ToolMetadata] = {}
    for module_path in (plugin.tools_module_path, plugin.hooks_module_path):
        if module_path is not None:
            declared.update(plugin_imports.declared_tool_metadata(module_path))
    return declared


def _raise_if_host_control_exception(exc: BaseException) -> None:
    if not isinstance(exc, (Exception, SystemExit)):
        raise exc


def _canonical_plugin_modules() -> dict[str, ModuleType]:
    """Return the canonical plugin modules in sys.modules: those under the canonical prefix and the root packages."""
    return _modules_named(tuple(_ROOT_PACKAGES), PLUGIN_MODULE_PREFIX)


def _plugin_modules(plugin: plugin_imports.PluginBase) -> dict[str, ModuleType]:
    """Return one plugin's canonical modules: those under its own packages and under the package names of its root."""
    return _modules_named(
        (
            plugin_imports.plugin_package_name(plugin.name, plugin.root),
            *([] if plugin.package is None else [plugin.package]),
            *(package for package, root in tuple(_ROOT_PACKAGES.items()) if root == plugin.root),
        ),
    )


def _modules_named(packages: tuple[str, ...], *prefixes: str) -> dict[str, ModuleType]:
    """Return the modules in sys.modules that are or are under ``packages``, or whose names start with ``prefixes``."""
    starts = (*prefixes, *(f"{package}." for package in packages))
    return {
        module_name: module
        for module_name, module in tuple(sys.modules.items())
        if (module_name in packages or module_name.startswith(starts)) and module is not None
    }


def _evict_plugin_modules(
    plugin: plugin_imports.PluginBase,
) -> tuple[dict[str, ModuleType], dict[str, plugin_imports.ModuleCacheEntry]]:
    """Remove one plugin's canonical modules and their module cache entries, and return both."""
    modules = _plugin_modules(plugin)
    cache = {name: entry for name, entry in plugin_imports.MODULE_IMPORT_CACHE.items() if name in modules}
    _remove_modules(modules)
    for module_name in cache:
        del plugin_imports.MODULE_IMPORT_CACHE[module_name]
    return modules, cache


def _imported_from_root(
    root: Path,
    loaded_before: set[str],
    resolved_files: dict[str, str] | None = None,
    dir_cache: dict[str, str] | None = None,
) -> dict[str, ModuleType]:
    """Return the modules imported from ``root`` since ``loaded_before`` under a name outside the canonical prefix."""
    if resolved_files is None:
        resolved_files = {}
    if dir_cache is None:
        dir_cache = {}
    root_path = os.path.normcase(str(root))
    # Require a path boundary, keeping the separator when root is the filesystem root.
    root_prefix = root_path.rstrip(os.sep) + os.sep
    return {
        module_name: module
        for module_name, module in tuple(sys.modules.items())
        if module is not None
        and module_name not in loaded_before
        and not module_name.startswith(PLUGIN_MODULE_PREFIX)
        and _module_within(module, root_path, root_prefix, resolved_files, dir_cache)
    }


def _root_packages(root: Path, loaded_before: set[str]) -> set[str]:
    """Return the package names the modules imported since ``loaded_before`` reached ``root`` under."""
    packages: set[str] = set()
    for module_name, module in _imported_from_root(root, loaded_before).items():
        relative = plugin_imports.package_parts(root, Path(cast("str", module.__file__)).resolve())
        parts = tuple(module_name.split("."))
        depth = len(parts) - len(relative)
        # A vendored package maps to no root package.
        if depth > 0 and parts[depth:] == relative:
            packages.add(".".join(parts[:depth]))
    return packages


def _install_canonical_modules(
    modules: Mapping[str, ModuleType],
    module_cache: Mapping[str, plugin_imports.ModuleCacheEntry],
) -> None:
    """Make ``modules`` the canonical plugin modules in sys.modules, and ``module_cache`` the module cache."""
    _remove_modules(_canonical_plugin_modules())
    _reinstate_modules(modules)
    plugin_imports.MODULE_IMPORT_CACHE.clear()
    plugin_imports.MODULE_IMPORT_CACHE.update(module_cache)


def _remove_modules(modules: Mapping[str, ModuleType]) -> None:
    """Take ``modules`` out of sys.modules and off their parent packages, so importing them executes them again."""
    for module_name, module in modules.items():
        sys.modules.pop(module_name, None)
        parent_name, _, child_name = module_name.rpartition(".")
        if (parent := sys.modules.get(parent_name)) is not None and vars(parent).get(child_name) is module:
            delattr(parent, child_name)


def _reinstate_modules(modules: Mapping[str, ModuleType]) -> None:
    """Put ``modules`` in sys.modules, and on parent packages that lost them, as importing them does."""
    sys.modules.update(modules)
    for module_name, module in modules.items():
        parent_name, _, child_name = module_name.rpartition(".")
        # A package can rebind its submodule's name, such as to a function of the same name it re-exports.
        if (parent := sys.modules.get(parent_name)) is not None and child_name not in vars(parent):
            setattr(parent, child_name, module)


def _installed_generation(
    plugins: Mapping[Path, _LoadedPlugin],
    skipped: tuple[SkippedPlugin, ...] = (),
    *,
    primary_owned: bool = False,
    memory: MemoryRuntime | None = None,
    primary_publication: PluginGeneration | None = None,
) -> PluginGeneration:
    """Return a generation of ``plugins`` holding the canonical plugin modules and module cache installed now."""
    return PluginGeneration(
        plugins=MappingProxyType(dict(plugins)),
        skipped=skipped,
        modules=MappingProxyType(_canonical_plugin_modules()),
        module_cache=MappingProxyType(dict(plugin_imports.MODULE_IMPORT_CACHE)),
        primary_owned=primary_owned,
        memory=memory,
        _primary_publication=primary_publication,
    )


def _mcp_tool_entries(mcp_servers: Mapping[str, MCPServerConfig]) -> dict[str, ToolMetadata]:
    # Deferred: the MCP registry imports this module through the tool runtime context its toolkit reads.
    from mindroom.mcp.registry import mcp_tool_entries  # noqa: PLC0415

    return mcp_tool_entries(mcp_servers)


def with_toolkit_grants(
    registry: ToolRegistry,
    grants: ToolkitGrants,
    mcp_servers: Mapping[str, MCPServerConfig],
) -> ToolRegistry:
    """Apply the same toolkit name reservations to preflight and loaded plugin registries."""
    if not grants:
        return registry
    from mindroom.config.models import TOOL_PRESETS  # noqa: PLC0415 - keep tool registry imports slim.
    from mindroom.mcp.registry import mcp_tool_name  # noqa: PLC0415 - MCP toolkits import the plugin system.

    # The agent catalog reserves "agent" for generated functions.
    reserved = TOOL_PRESETS.keys() | {"agent"} | {mcp_tool_name(server_id) for server_id in mcp_servers}
    return registry.with_toolkit_grants(grants, reserved_names=reserved)


def prepare_plugins(config: Config, runtime_paths: RuntimePaths) -> PluginGeneration:
    """Load ``config``'s plugins fresh into an unpublished generation, leaving the installed modules in place.

    A plugin that fails to load is skipped, unless its entry is required. A required plugin that fails, or a structural
    error, such as two configured plugins with one manifest name or two plugins registering one tool, raises, and
    nothing this preparation started keeps running.
    """
    with staged_plugins(config, runtime_paths) as generation:
        return generation


@contextmanager
def staged_plugins(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    check_model_modules: bool = False,
) -> Iterator[PluginGeneration]:
    """Load ``config``'s plugins fresh, as ``prepare_plugins`` does, with their modules importable during the block.

    The installed modules return when the block ends, so code the block runs, such as a plugin callback's lazy relative
    import, finds the staged modules; another thread's import meanwhile can see them too.
    A compatibility check imports every declared model module without preparing a binder.
    """
    with _PLUGIN_LOCK:
        installed_modules = _canonical_plugin_modules()
        installed_cache = dict(plugin_imports.MODULE_IMPORT_CACHE)
        installed_manifests = dict(plugin_imports.PLUGIN_CACHE)
        try:
            _install_canonical_modules({}, {})
            plugin_imports.PLUGIN_CACHE.clear()
            mode = "check" if check_model_modules else "primary"
            plugins, skipped, _, binding = _load_plugins(config, runtime_paths, previous=None, mode=mode)
            generation = replace(_installed_generation(plugins, skipped, primary_owned=True), model_stage=binding)
            _log_loaded_plugins(generation)
            yield generation
        finally:
            _install_canonical_modules(installed_modules, installed_cache)
            plugin_imports.PLUGIN_CACHE.clear()
            plugin_imports.PLUGIN_CACHE.update(installed_manifests)


def raise_if_required_plugin_skipped(config: Config, skipped: Iterable[SkippedPlugin]) -> None:
    """Raise with the reason each enabled, required plugin failed to load."""
    required = {entry.path for entry in config.plugins if entry.enabled and entry.required}
    failures = [
        f"Required plugin {plugin.path} failed to load: {plugin.error}" for plugin in skipped if plugin.path in required
    ]
    if failures:
        raise PluginValidationError("; ".join(failures))


def publish_plugins(generation: PluginGeneration) -> PluginReloadResult:
    """Make ``generation`` this process's published plugins, cancelling the tasks of the modules it replaces."""
    global _PUBLISHED
    with _PLUGIN_LOCK:
        kept = {id(module) for module in generation.modules.values()}
        replaced = [*_canonical_plugin_modules().values(), *_PUBLISHED.modules.values()]
        cancelled_task_count = _cancel_module_tasks(module for module in replaced if id(module) not in kept)
        _install_canonical_modules(generation.modules, generation.module_cache)
        _clear_configured_plugin_roots_cache()
        _PUBLISHED = generation
    return PluginReloadResult(
        active_plugin_names=tuple(plugin.name for plugin in generation.plugins.values()),
        cancelled_task_count=cancelled_task_count,
        skipped=generation.skipped,
    )


def release_plugins(generation: PluginGeneration) -> None:
    """Unpublish this generation or its worker snapshot, leaving newer primary publications alone."""
    with _PLUGIN_LOCK:
        if _PUBLISHED is generation or _PUBLISHED.primary_publication is generation:
            publish_plugins(PluginGeneration())


def plugin_process_state(plugin_name: str) -> dict[str, Any]:
    """Return the state ``plugin_name``'s lifespans share for this process; reloads cancel no task held in it."""
    return _PROCESS_STATE.setdefault(plugin_name, {})


def dispose_plugins(generation: PluginGeneration) -> None:
    """Cancel the tasks of a generation that will not be published."""
    with _PLUGIN_LOCK:
        published = {id(module) for module in _PUBLISHED.modules.values()}
        _cancel_module_tasks(module for module in generation.modules.values() if id(module) not in published)


def refresh_plugins(config: Config, runtime_paths: RuntimePaths) -> ConfigPlugins:
    """Load ``config``'s plugins into this process's generation and return ``config``'s view; the worker's publisher.

    Unchanged plugins stay as installed, and each module of a plugin whose tools, hooks, or OAuth module changed
    executes again, on every worker request, ending the tasks of the modules they replace. The generation only grows
    or refreshes, so another request's config keeps the plugins it loaded. A worker-loaded plugin that fails to load
    is dropped until it loads again. Plugins installed by the primary stay untouched until a primary reload, even if
    their files change. Workers serve no HTTP routes or origins and run no lifespans, so they never load routes,
    origin, or lifecycle modules themselves.
    """
    with _PLUGIN_LOCK:
        return _refresh_plugins_locked(config, runtime_paths, mode="worker")


def load_headless_plugins(config: Config, runtime_paths: RuntimePaths) -> ConfigPlugins:
    """Load plugins additively for headless runs, refusing enabled plugins in a primary-owned process."""
    with _PLUGIN_LOCK:
        if config.model_stage is None and not any(entry.enabled for entry in config.plugins):
            validate_memory_plugins(config, ())
            config._headless_model_stage = False
            return config_plugins(config, runtime_paths)
        if _PUBLISHED.primary_owned:
            msg = (
                "Cannot run headless with enabled plugins inside a running MindRoom process; run in a separate process."
            )
            raise HeadlessPluginOwnershipError(msg)
        return _refresh_plugins_locked(config, runtime_paths, mode="headless")


def _refresh_plugins_locked(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    mode: Literal["headless", "worker"],
) -> ConfigPlugins:
    published = _PUBLISHED
    plugins, skipped, replaced, binding = _load_plugins(config, runtime_paths, previous=published, mode=mode)
    if mode == "headless":
        config._headless_model_stage = binding or False
    failed_roots = {
        root
        for plugin in skipped
        if (root := plugin.root) is not None
        and (existing := published.plugins.get(root)) is not None
        and not (published.primary_owned and existing.primary_modules)
    }
    changed = any(published.plugins.get(root) is not plugin for root, plugin in plugins.items())
    if changed or failed_roots:
        generation = _installed_generation(
            {
                **{root: plugin for root, plugin in published.plugins.items() if root not in failed_roots},
                **plugins,
            },
            primary_owned=published.primary_owned,
            memory=published.memory,
            primary_publication=published.primary_publication,
        )
        generation = replace(generation, model_stage=published.model_stage)
        if changed:
            _log_loaded_plugins(generation)
        publish_plugins(generation)
        # Publishing ends the tasks of the modules the last generation held, not of those imported since.
        held = {id(module) for module in published.modules.values()}
        _cancel_module_tasks(module for module in replaced.values() if id(module) not in held)
    return config_plugins(config, runtime_paths)


def worker_preload_plugin_paths(config: Config, runtime_paths: RuntimePaths) -> tuple[str, ...]:
    """Return the configured paths of ``config``'s leading enabled plugins whose manifests set ``worker_preload``.

    Plugins import in config order, so one that follows an enabled plugin that does not opt in is not preloaded.
    Neither is one under ``~``, which a call with another HOME reads as another directory than the worker did when it
    started; every other path is read against the config's directory or the installed packages, the same in each call.
    """
    opted: list[str] = []
    for entry in config.plugins:
        if not entry.enabled:
            continue
        try:
            if Path(entry.path).as_posix().startswith("~"):  # As ``expanduser`` reads it: ``./~/x`` is ``~/x`` too.
                break
            root = plugin_imports.resolve_plugin_root(entry.path, runtime_paths)
            if not plugin_imports.load_plugin_base(root).worker_preload:
                break
        except Exception:  # The load that follows reports a plugin that does not resolve.
            break
        opted.append(entry.path)
    return tuple(opted)


def preload_plugins(config: Config, runtime_paths: RuntimePaths) -> bool:
    """Import ``config``'s plugins for the processes forked from this one, which reuse them as long as it runs.

    Returns False when one of them did not load, which leaves this process unfit to fork from.
    """
    with _PLUGIN_LOCK:
        plugins, skipped, _, _ = _load_plugins(config, runtime_paths, previous=None, mode="worker")
        if not skipped:
            publish_plugins(_installed_generation(plugins))
    return not skipped


def validate_memory_plugins(
    config: Config,
    available: Collection[str],
    *,
    selectors: Mapping[str, str] | None = None,
) -> None:
    """A selected provider is mandatory even when its plugin is optional."""
    if selectors is None:
        selectors = memory_plugin_selectors(config)
    for field_name, name in selectors.items():
        if name not in available:
            msg = (
                f"{field_name}: plugin:{name} requires an enabled, loadable plugin named '{name}' with a memory_module"
            )
            raise PluginValidationError(msg)


def _missing_model_stage(selector: str) -> Never:
    msg = f"model_stage: {selector} requires an enabled, loadable plugin with a model_module"
    raise PluginValidationError(msg)


def candidate_tool_registry(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    runner_mode: bool = False,
) -> tuple[ToolRegistry, tuple[SkippedPlugin, ...]]:
    """Return the tools a candidate config can build and the plugins that failed to load, changing nothing live.

    A plugin the published generation loaded from unchanged source is not executed again. A new or changed one
    executes in fresh module instances under the package's import name or a temporary path-plugin namespace.
    Those instances are removed and their tasks cancelled afterwards. The check holds the plugin lock so that no
    other plugin load runs meanwhile.
    """
    import mindroom.tools  # noqa: F401, PLC0415 - built-ins register before any plugin may collide with them.

    with _PLUGIN_LOCK:
        plugin_bases, skipped, _ = plugin_imports.collect_plugin_bases(config.plugins, runtime_paths)
        if not runner_mode:
            validate_memory_plugins(config, {base.name for base, _ in plugin_bases if base.memory_module_path})
        model_found = False
        unresolved = {plugin.path for plugin in skipped}
        plugin_tools: dict[str, tuple[str, ToolMetadata]] = {}
        plugin_commands: list[RegisteredPluginCommand] = []
        unavailable: dict[str, ToolMetadata] = {}
        # These caches assume symlinks are not retargeted during candidate validation.
        resolved_files: dict[str, str] = {}
        dir_cache: dict[str, str] = {}
        for plugin, plugin_entry in plugin_bases:
            loaded = _PUBLISHED.plugins.get(plugin.root)
            needs_model = not runner_mode and config.model_stage == f"plugin:{plugin.name}"
            collected = plugin if needs_model else replace(plugin, model_module_path=None)
            if loaded is not None and _loaded_from_current_source(loaded, collected):
                tools: Mapping[str, ToolMetadata] = loaded.tools
                commands = loaded.discovered_commands
            else:
                plugin_base = plugin_imports.outside_other_plugins(collected)
                registrations: dict[str, ToolMetadata] = {}
                completed: list[str] = []
                try:
                    commands = _execute_candidate_plugin(
                        plugin_base,
                        registrations,
                        completed,
                        resolved_files,
                        dir_cache,
                    )
                except (Exception, SystemExit) as exc:
                    skipped.append(_skipped_plugin(plugin_entry, plugin_base, exc))
                    if plugin_base.tools_module_path is not None and "tools" not in completed:
                        unresolved.add(plugin_base.name)
                    unavailable.update(_declared_tools(plugin_base))
                    unavailable.update(registrations)
                    continue
                tools = registrations
            if collected.model_module_path is not None:
                model_found = True
            _add_plugin_tools(plugin_tools, collected.name, tools)
            plugin_commands.extend(commands)
        if not runner_mode and config.model_stage is not None and not model_found:
            _missing_model_stage(config.model_stage)
        CommandRegistry(plugin_commands)
        registry = compose_tool_registry(
            {name: metadata for name, (_, metadata) in plugin_tools.items()},
            _mcp_tool_entries(config.mcp_servers),
            unavailable=unavailable,
            unresolved_plugin_sources=frozenset(unresolved),
        )
    return registry, tuple(skipped)


def mask_runtime_unavailable_tools(registry: ToolRegistry, runtime_paths: RuntimePaths) -> ToolRegistry:
    """Keep registered tools that cannot run here out of runtime tool selection."""
    return replace(
        registry,
        runtime_unavailable=frozenset(name for name in registry if egress_tool_unavailable(name, runtime_paths)),
    )


def _execute_candidate_plugin(
    plugin: plugin_imports.PluginBase,
    registrations: dict[str, ToolMetadata],
    completed: list[str],
    resolved_files: dict[str, str],
    dir_cache: dict[str, str],
) -> tuple[RegisteredPluginCommand, ...]:
    """Execute fresh module instances, registering the plugin's tools and discovering its commands.

    Package plugins use their normal import names, setting aside installed modules; path plugins get a temporary prefix.
    Afterwards remove the candidate modules, cancel their tasks, and restore the installed modules.
    Modules under the canonical prefix that another thread imports meanwhile stay.
    """
    prefix = f"{CANDIDATE_PLUGIN_MODULE_PREFIX}{next(_CANDIDATE_NAMESPACES)}_"
    existing = _imported_from_root(plugin.root, set(), resolved_files, dir_cache)
    _remove_modules(existing)
    loaded_before = set(sys.modules)
    try:
        command_modules: list[ModuleType] = []
        # A file that serves several kinds executes once, and each kind it serves is checked on that module.
        for kind, module_path in (
            ("tools", plugin.tools_module_path),
            ("hooks", plugin.hooks_module_path),
            ("oauth", plugin.oauth_module_path),
            ("model", plugin.model_module_path),
        ):
            entry = _load_plugin_module(plugin, module_path, kind=kind, prefix=prefix)
            if entry is None:
                continue
            if kind == "tools":
                registrations.update(entry.registrations)
            if kind == "oauth":
                _oauth_provider_callback(entry.module)
            elif kind == "model":
                _model_stage_factory(entry.module)
            else:
                command_modules.append(entry.module)
            completed.append(kind)
        return iter_module_commands(*command_modules, plugin_name=plugin.name)
    finally:
        # Absolute imports of a nested plugin may have introduced its package ancestors outside plugin.root.
        # Remove the newly imported package tree as well, without evicting any already live ancestor.
        packages = ()
        if plugin.package is not None:
            parts = plugin.package.split(".")
            for depth in range(1, len(parts) + 1):
                package = ".".join(parts[:depth])
                if package not in loaded_before:
                    packages = (package,)
                    break
        candidate_modules = {
            **{name: module for name, module in _modules_named(packages, prefix).items() if name not in loaded_before},
            **_imported_from_root(plugin.root, loaded_before, resolved_files, dir_cache),
        }
        _remove_modules(candidate_modules)
        _cancel_module_tasks(candidate_modules.values())
        _reinstate_modules(existing)


def _module_within(
    module: ModuleType,
    root_path: str,
    root_prefix: str,
    resolved_files: dict[str, str],
    dir_cache: dict[str, str],
) -> bool:
    module_file = getattr(module, "__file__", None)
    if not isinstance(module_file, str):
        return False
    if (resolved := resolved_files.get(module_file)) is None:
        dirname, base = os.path.split(module_file)
        if (resolved_dir := dir_cache.get(dirname)) is None:
            dir_cache[dirname] = resolved_dir = os.path.realpath(dirname)
        # Avoid constructing a Path for every entry in sys.modules.
        candidate = os.path.join(resolved_dir, base)  # noqa: PTH118
        if base in ("", ".", "..") or os.path.islink(candidate):  # noqa: PTH114
            candidate = os.path.realpath(module_file)
        resolved_files[module_file] = resolved = os.path.normcase(candidate)
    return resolved == root_path or resolved.startswith(root_prefix)


def _skipped_plugin(
    entry: PluginEntryConfig,
    plugin: plugin_imports.PluginBase,
    exc: BaseException,
) -> SkippedPlugin:
    """Log one plugin that failed to load and return the record of its skip."""
    plugin_imports.log_failed_plugin_entry(entry, plugin.root, exc)
    if isinstance(exc, Exception):
        return SkippedPlugin(entry.path, exc, plugin.root)
    msg = f"Plugin materialization failed for {plugin.root}: {exc}"
    return SkippedPlugin(entry.path, plugin_imports.PluginValidationError(msg), plugin.root)


def _add_plugin_tools(
    plugin_tools: dict[str, tuple[str, ToolMetadata]],
    plugin_name: str,
    tools: Mapping[str, ToolMetadata],
) -> None:
    for tool_name, metadata in tools.items():
        owner = plugin_tools.get(tool_name)
        if owner is not None and owner[0] != plugin_name:
            msg = f"Plugin tool '{tool_name}' conflicts between plugins '{owner[0]}' and '{plugin_name}'."
            raise ToolMetadataValidationError(msg)
        plugin_tools[tool_name] = (plugin_name, metadata)


def _loaded_from_current_source(loaded: _LoadedPlugin, plugin: plugin_imports.PluginBase) -> bool:
    """Return whether ``loaded`` executed ``plugin``'s current modules under its current name."""
    return loaded.name == plugin.name and loaded.source == _plugin_source(plugin)


def _plugin_source(plugin: plugin_imports.PluginBase) -> tuple[tuple[Path, float], ...] | None:
    """Return the paths and mtimes of one plugin's modules, or None when one cannot be read."""
    if plugin.model_module_path is None:
        return _module_source(plugin.tools_module_path, plugin.hooks_module_path, plugin.oauth_module_path)
    return tuple(sorted(tree_snapshot(plugin.root).items()))


def _module_source(*modules: Path | None) -> tuple[tuple[Path, float], ...] | None:
    paths = dict.fromkeys(path for path in modules if path is not None)
    try:
        return tuple((path, path.stat().st_mtime) for path in paths)
    except OSError:
        return None


def _compile_commands(plugins: Iterable[_LoadedPlugin]) -> CommandRegistry:
    return CommandRegistry(item for plugin in plugins for item in plugin.discovered_commands)


def _prepare_model_stage(config: Config, paths: RuntimePaths, generation: PluginGeneration) -> StageBinding | None:
    selector = config.model_stage
    if selector is None:
        return None
    for plugin in ConfigPlugins.of(generation, config, paths)._configured:
        loaded = plugin.loaded
        if loaded and selector == f"plugin:{loaded.name}" and (factory := loaded.model_factory):
            msg = f"model_stage: {selector} could not prepare its model binder"
            settings = deepcopy(plugin.entry_config.settings)
            try:
                bind = factory(deepcopy(settings), plugin_state_root(paths.storage_root, loaded.name))
                if callable(bind) and not inspect.iscoroutinefunction(bind):
                    inspect.signature(bind).bind(None, None, None)
                    inputs = plugin.entry_config.hook_inputs_key() or settings
                    key = (paths.config_path, paths.storage_root, selector, loaded.root, inputs, loaded.source)
                    return key, bind
            except (Exception, SystemExit):
                raise PluginValidationError(msg) from None
            raise PluginValidationError(msg)
    _missing_model_stage(selector)


def _load_plugins(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    previous: PluginGeneration | None,
    mode: Literal["primary", "headless", "worker", "check"],
) -> tuple[dict[Path, _LoadedPlugin], tuple[SkippedPlugin, ...], dict[str, ModuleType], StageBinding | None]:
    """Load ``config``'s enabled plugins through the canonical module cache, skipping each one that fails.

    Their routes, origin, and lifecycle modules are imported only in primary mode. Also returns the modules
    that the plugins loading afresh replaced. A structural error raises with the canonical modules as they were before
    the load and stops what it executed.
    """
    import mindroom.tools  # noqa: F401, PLC0415 - built-ins register before any plugin may collide with them.

    installed_modules = _canonical_plugin_modules()
    installed_cache = dict(plugin_imports.MODULE_IMPORT_CACHE)
    try:
        plugins, skipped, replaced = _load_each_plugin(
            config,
            runtime_paths,
            previous=previous,
            mode=mode,
        )
        _compile_commands(plugins.values())
        binding = None
        if mode != "worker":
            raise_if_required_plugin_skipped(config, skipped)
            validate_memory_plugins(config, {p.name for p in plugins.values() if p.memory_factory is not None})
            if mode != "check":
                binding = _prepare_model_stage(config, runtime_paths, PluginGeneration(plugins))
    except BaseException:
        installed = {id(module) for module in installed_modules.values()}
        _cancel_module_tasks(module for module in _canonical_plugin_modules().values() if id(module) not in installed)
        _install_canonical_modules(installed_modules, installed_cache)
        raise
    else:
        return plugins, skipped, replaced, binding


def _load_each_plugin(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    previous: PluginGeneration | None,
    mode: Literal["primary", "headless", "worker", "check"],
) -> tuple[dict[Path, _LoadedPlugin], tuple[SkippedPlugin, ...], dict[str, ModuleType]]:
    primary_modules = mode in {"primary", "check"}
    memory_modules = mode != "worker"
    retained = (
        {root: plugin for root, plugin in previous.plugins.items() if plugin.primary_modules}
        if not primary_modules and previous is not None and previous.primary_owned
        else {}
    )
    plugin_bases, skipped, retained_roots = plugin_imports.collect_plugin_bases(
        config.plugins,
        runtime_paths,
        retained_names={root: plugin.name for root, plugin in retained.items()},
    )
    plugins = {root: retained[root] for root in retained_roots}
    replaced: dict[str, ModuleType] = {}
    for base, plugin_entry in plugin_bases:
        needs_model = mode == "check" or (memory_modules and config.model_stage == f"plugin:{base.name}")
        collected = base if needs_model else replace(base, model_module_path=None)
        loaded = previous.plugins.get(collected.root) if previous is not None else None
        if (
            loaded is not None
            and _loaded_from_current_source(loaded, collected)
            and loaded.memory_modules == memory_modules
            and (not memory_modules or loaded.memory_source == _module_source(collected.memory_module_path))
        ):
            plugins[collected.root] = _with_current_manifest(loaded, collected)
            continue
        plugin_base = plugin_imports.outside_other_plugins(collected)
        # The plugin loads whole: each of its modules executes once, and the modules under its root's package names
        # leave with them, so they share one instance of each other and their tools register again.
        installed_modules, installed_cache = _evict_plugin_modules(plugin_base)
        try:
            plugin = _materialize_plugin(plugin_base, primary_modules=primary_modules, memory_modules=memory_modules)
        except BaseException as exc:
            _dispose_failed_plugin(plugin_base, installed_modules, installed_cache)
            _raise_if_host_control_exception(exc)
            skipped.append(_skipped_plugin(plugin_entry, plugin_base, exc))
            continue
        plugins[plugin_base.root] = plugin
        replaced.update(installed_modules)
    plugin_tools: dict[str, tuple[str, ToolMetadata]] = {}
    for plugin in plugins.values():
        _add_plugin_tools(plugin_tools, plugin.name, plugin.tools)
    # The config's MCP servers name tools too, so a plugin tool taking one of those names fails the load as a whole.
    compose_tool_registry(
        {name: metadata for name, (_, metadata) in plugin_tools.items()},
        _mcp_tool_entries(config.mcp_servers),
    )
    return plugins, tuple(skipped), replaced


def _dispose_failed_plugin(
    plugin: plugin_imports.PluginBase,
    installed_modules: dict[str, ModuleType],
    installed_cache: dict[str, plugin_imports.ModuleCacheEntry],
) -> None:
    """Cancel the tasks of a failed plugin's newly executed modules and reinstate its installed ones."""
    installed = {id(module) for module in installed_modules.values()}
    executed, _ = _evict_plugin_modules(plugin)
    _cancel_module_tasks(module for module in executed.values() if id(module) not in installed)
    _reinstate_modules(installed_modules)
    plugin_imports.MODULE_IMPORT_CACHE.update(installed_cache)


def _with_current_manifest(loaded: _LoadedPlugin, plugin: plugin_imports.PluginBase) -> _LoadedPlugin:
    """Return ``loaded``, whose modules are unchanged, with what ``plugin``'s manifest declares now; itself if equal."""
    if (
        loaded.mindroom_plugin_api == plugin.mindroom_plugin_api
        and loaded.skill_dirs == tuple(plugin.skill_dirs)
        and loaded.reserved_namespaces == plugin.reserved_namespaces
    ):
        return loaded
    return replace(
        loaded,
        mindroom_plugin_api=plugin.mindroom_plugin_api,
        skill_dirs=tuple(plugin.skill_dirs),
        reserved_namespaces=plugin.reserved_namespaces,
    )


def _materialize_plugin(
    plugin: plugin_imports.PluginBase,
    *,
    primary_modules: bool,
    memory_modules: bool,
) -> _LoadedPlugin:
    # Read before any module executes, so a module edited while the load runs counts as changed at the next refresh.
    source = _plugin_source(plugin)
    memory_path = plugin.memory_module_path if memory_modules else None
    memory_source = _module_source(memory_path)
    tools_entry = _load_plugin_module(plugin, plugin.tools_module_path, kind="tools")
    # Without its own hooks module, a plugin's hooks live in its tools module.
    hooks_entry = (
        tools_entry
        if plugin.hooks_module_path is None
        else _load_plugin_module(plugin, plugin.hooks_module_path, kind="hooks")
    )
    oauth_entry = _load_plugin_module(plugin, plugin.oauth_module_path, kind="oauth")
    memory_entry = _load_plugin_module(plugin, memory_path, kind="memory")
    memory_factory = _memory_factory(memory_entry.module) if memory_entry is not None else None
    model_entry = _load_plugin_module(plugin, plugin.model_module_path, kind="model")
    # A broken routes, origin, or lifecycle module costs only what it serves: a reload must not take the plugin's tools
    # from agents. The lifecycle module loads last, so a helper module it shares with the tools module registers its
    # tools while the tools module loads.
    routes_app, routes_error = _load_primary_module(
        plugin,
        plugin.routes_module_path if primary_modules else None,
        kind="routes",
        build=lambda module: _plugin_routes_app(module, kind="routes"),
        failure="Plugin routes failed to load; serving none",
    )
    origin, origin_error = _load_primary_module(
        plugin,
        plugin.origin_module_path if primary_modules else None,
        kind="origin",
        build=lambda module: (_origin_serves(module), _plugin_routes_app(module, kind="origin")),
        failure="Plugin origin module failed to load; serving no origins",
    )
    origin_serves, origin_app = origin or (None, None)
    lifespan, lifespan_error = _load_primary_module(
        plugin,
        plugin.lifecycle_module_path if primary_modules else None,
        kind="lifecycle",
        build=_plugin_lifespan,
        failure="Plugin lifecycle module failed to load; running no lifespan",
    )
    hooks_module = hooks_entry.module if hooks_entry is not None else None
    return _LoadedPlugin(
        name=plugin.name,
        mindroom_plugin_api=plugin.mindroom_plugin_api,
        root=plugin.root,
        skill_dirs=tuple(plugin.skill_dirs),
        reserved_namespaces=plugin.reserved_namespaces,
        # A source that could not be read never matches, so the next refresh loads the plugin again.
        source=source or (),
        # A plugin's tools are the ones its tools module registers.
        tools=tools_entry.registrations if tools_entry is not None else MappingProxyType({}),
        discovered_hooks=tuple(iter_module_hooks(hooks_module)) if hooks_module is not None else (),
        discovered_automations=tuple(iter_module_automations(hooks_module)) if hooks_module is not None else (),
        discovered_commands=iter_module_commands(
            *(entry.module for entry in (tools_entry, hooks_entry) if entry is not None),
            plugin_name=plugin.name,
        ),
        oauth_callback=_oauth_provider_callback(oauth_entry.module) if oauth_entry is not None else None,
        primary_modules=primary_modules,
        memory_modules=memory_modules,
        memory_source=memory_source or (),
        memory_factory=memory_factory,
        model_factory=_model_stage_factory(model_entry.module) if model_entry is not None else None,
        routes_app=routes_app,
        routes_error=routes_error,
        lifespan=lifespan,
        lifespan_error=lifespan_error,
        origin_app=origin_app,
        origin_serves=origin_serves,
        origin_error=origin_error,
    )


def _load_primary_module[T](
    plugin: plugin_imports.PluginBase,
    module_path: Path | None,
    *,
    kind: str,
    build: Callable[[ModuleType], T],
    failure: str,
) -> tuple[T | None, plugin_imports.PluginValidationError | None]:
    """Load the module at ``module_path`` and build what it serves, or log ``failure`` and return why it cannot."""
    if module_path is None:
        return None, None
    try:
        entry = _load_plugin_module(plugin, module_path, kind=kind)
        assert entry is not None
        return build(entry.module), None
    except plugin_imports.PluginValidationError as error:
        logger.warning(failure, plugin_name=plugin.name, error=str(error))
        return None, error


def _oauth_provider_callback(module: ModuleType) -> Callable[..., object]:
    callback = vars(module).get("register_oauth_providers")
    if not callable(callback):
        msg = "OAuth plugin module must define callable register_oauth_providers(settings, runtime_paths)"
        raise plugin_imports.PluginValidationError(msg)
    return callback


def _memory_factory(module: ModuleType) -> MemoryFactory:
    factory = vars(module).get("create_memory_backend")
    msg = "Memory plugin module must define async def create_memory_backend(settings, runtime_paths)"
    if not inspect.iscoroutinefunction(factory):
        raise PluginValidationError(msg)
    try:
        inspect.signature(factory).bind({}, None)
    except (TypeError, ValueError):
        raise PluginValidationError(msg) from None
    return factory


def _model_stage_factory(module: ModuleType) -> _ModelStageFactory:
    factory = vars(module).get("create_model_stage")
    if callable(factory) and not inspect.iscoroutinefunction(factory):
        with suppress(TypeError, ValueError):
            inspect.signature(factory).bind(None, None)
            return cast("_ModelStageFactory", factory)
    msg = "Model plugin module must define synchronous create_model_stage(settings, state_root)"
    raise PluginValidationError(msg)


def _plugin_lifespan(module: ModuleType) -> PluginLifespan:
    lifespan = vars(module).get("lifespan")
    if not callable(lifespan):
        msg = "Plugin lifecycle module must define lifespan(lifecycle), returning an async context manager"
        raise plugin_imports.PluginValidationError(msg)
    return lifespan


def _origin_serves(module: ModuleType) -> Callable[[str], Awaitable[object]] | None:
    serves = vars(module).get("serves")
    # Only a coroutine can be held to its deadline without blocking the server or holding a thread.
    if serves is not None and not inspect.iscoroutinefunction(serves):
        msg = "Plugin origin module's serves must be async def serves(label)"
        raise plugin_imports.PluginValidationError(msg)
    return serves


def _router_form_limits(routes: Sequence[BaseRoute], inherited: _FormLimits) -> Iterator[_FormLimits]:
    """Resolve inherited form defaults, which FastAPI does not expose on RouteContext."""
    from fastapi.routing import _IncludedRouter  # noqa: PLC0415 - keep FastAPI out of slim entry points

    for route in routes:
        if isinstance(route, _IncludedRouter):
            limits: _FormLimits = {**inherited, **route.include_context.form_limits}
            for candidate in route.effective_candidates():
                if isinstance(candidate, _IncludedRouter):
                    yield from _router_form_limits((candidate,), limits)
                else:
                    yield limits
        else:
            yield inherited


def _plugin_routes_app(module: ModuleType, *, kind: str) -> PluginRoutesApp:
    """Build the app that serves the module's ``router``, once, so a router FastAPI cannot serve fails as it loads."""
    # Deferred: workers and slim entry points load plugins too, and only routes and origin modules need FastAPI.
    from fastapi import APIRouter, FastAPI, WebSocket, status  # noqa: PLC0415
    from fastapi.exceptions import RequestValidationError  # noqa: PLC0415
    from fastapi.responses import JSONResponse  # noqa: PLC0415
    from fastapi.routing import iter_route_contexts  # noqa: PLC0415

    from mindroom.http_validation import validation_error_response  # noqa: PLC0415

    router = vars(module).get("router")
    if not isinstance(router, APIRouter):
        msg = f"Plugin {kind} module must define router: APIRouter"
        raise plugin_imports.PluginValidationError(msg)

    async def plugin_inactive(connection: HTTPConnection, error: Exception) -> JSONResponse | None:
        """Answer a route that used its context while its plugin is not active with 503, or close its websocket."""
        if isinstance(connection, WebSocket):
            await connection.close(status.WS_1013_TRY_AGAIN_LATER, str(error))
            return None
        return JSONResponse({"detail": str(error)}, status_code=503)

    # Errors are answered as the main API answers them, so a rejected body is not echoed back. FastAPI types these
    # handlers for requests only, but Starlette calls them for websockets too.
    exception_handlers: dict[Any, Any] = {
        RequestValidationError: validation_error_response,
        PluginInactiveError: plugin_inactive,
    }
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None, exception_handlers=exception_handlers)
    try:
        app.include_router(router)
        # Only after include_router do dependency trees include router-wide guards.
        routes = tuple(iter_route_contexts(app.routes)) if kind == "routes" else ()
        form_limits = tuple(_router_form_limits(app.routes, app.router.form_limits)) if routes else ()
    except Exception as error:  # FastAPI refuses some routers only at inclusion or resolution.
        msg = f"Plugin router cannot be served: {error}"
        raise plugin_imports.PluginValidationError(msg) from error
    # Use the stack, not the app, to keep the outer app and its client sessions and membership on ``request.app``.
    return PluginRoutesApp(app.build_middleware_stack(), routes, form_limits, exception_handlers)


@contextmanager
def _plugin_route_dispatch_context(route: RouteContext, scope: Scope) -> Iterator[None]:
    """Call the original APIRoute under FastAPI's inclusion context, as direct dispatch does."""
    from fastapi.routing import (  # noqa: PLC0415 - keep FastAPI out of slim entry points
        _FASTAPI_EFFECTIVE_ROUTE_CONTEXT_KEY,
        _SCOPE_MISSING,
        _get_fastapi_scope,
        _restore_fastapi_scope_key,
    )

    key = _FASTAPI_EFFECTIVE_ROUTE_CONTEXT_KEY
    fastapi_scope = _get_fastapi_scope(scope)
    previous = fastapi_scope.get(key, _SCOPE_MISSING)
    fastapi_scope[key] = route._route_context
    try:
        yield
    finally:
        _restore_fastapi_scope_key(scope, key, previous)


@dataclass(eq=False)
class PluginRoutesApp:
    """One plugin's routes or origin app, which tracks its open websockets so a reload that replaces it can close them."""

    app: ASGIApp
    _routes: tuple[RouteContext, ...]
    _form_limits: tuple[_FormLimits, ...]
    _exception_handlers: dict[Any, Any]
    # Closes one open websocket each.
    _closers: set[Callable[[], Awaitable[None]]] = field(default_factory=set, init=False)

    def build_http_subset(self, is_allowed: Callable[[RouteContext], bool]) -> ASGIApp | None:
        """Build an HTTP stack in the original route order, replacing excluded handlers with 404s."""
        from fastapi import FastAPI  # noqa: PLC0415 - keep FastAPI out of slim entry points
        from fastapi.responses import JSONResponse  # noqa: PLC0415
        from fastapi.routing import APIRoute, _apply_router_form_limits  # noqa: PLC0415
        from starlette.routing import BaseRoute, Match  # noqa: PLC0415

        class ResolvedRoute(BaseRoute):
            def __init__(self, route: RouteContext) -> None:
                self._route = route

            def matches(self, scope: Scope) -> tuple[Match, Scope]:
                original = self._route.original_route
                if isinstance(original, APIRoute):
                    with _plugin_route_dispatch_context(self._route, scope):
                        return original.matches(scope)
                return self._route.matches(scope)

            def url_path_for(self, name: str, /, **path_params: object) -> URLPath:
                return self._route.url_path_for(name, **path_params)

        class AdmittedRoute(ResolvedRoute):
            def __init__(self, route: RouteContext, form_limits: _FormLimits) -> None:
                super().__init__(route)
                self._form_limits = form_limits

            async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
                original = self._route.original_route
                scope["route"] = original
                scope[ROUTE_TEMPLATE_SCOPE_KEY] = f"{scope.get('root_path', '')}{self._route.path_format}"
                _apply_router_form_limits(scope, self._form_limits)
                with _plugin_route_dispatch_context(self._route, scope):
                    await original.handle(scope, receive, send)

        class DeniedRoute(ResolvedRoute):
            def matches(self, scope: Scope) -> tuple[Match, Scope]:
                # Preserve FastAPI's GET fallback for HEAD without exposing other excluded partial matches.
                match, _ = super().matches(scope)
                original = self._route.original_route
                head_fallback = (
                    match is Match.PARTIAL
                    and isinstance(original, APIRoute)
                    and scope["method"] == "HEAD"
                    and "GET" in (original.methods or ())
                )
                # FastAPI ranks HEAD fallbacks by route, but does not need excluded path params.
                return (match if match is Match.FULL or head_fallback else Match.NONE), (
                    {"route": original} if head_fallback else {}
                )

            async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
                await JSONResponse({"detail": "Not Found"}, status_code=404)(scope, receive, send)

        admitted = tuple(isinstance(route.original_route, APIRoute) and is_allowed(route) for route in self._routes)
        if not any(admitted):
            return None

        subset = FastAPI(
            openapi_url=None,
            docs_url=None,
            redoc_url=None,
            # Slash redirects would advertise excluded paths and Matrix HTTP strips absolute Location headers.
            redirect_slashes=False,
            exception_handlers=self._exception_handlers,
        )
        subset.router.routes.extend(
            AdmittedRoute(route, limits) if allowed else DeniedRoute(route)
            for route, limits, allowed in zip(self._routes, self._form_limits, admitted, strict=True)
        )
        return subset.build_middleware_stack()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Serve one request or websocket, tracking a websocket until it ends."""
        if scope["type"] != "websocket":
            await self.app(scope, receive, send)
            return
        closed = False

        async def close() -> None:
            nonlocal closed
            closed = True
            # The route or its client may have ended the websocket already, which makes the server refuse the close.
            with suppress(OSError, RuntimeError):
                await send({"type": "websocket.close", "code": 1012})

        async def tracked_send(message: Message) -> None:
            if closed:
                # As when its client left: the route ends rather than send on a closed websocket. Deferred, as
                # FastAPI is above: workers and slim entry points load this module too.
                from starlette.websockets import WebSocketDisconnect  # noqa: PLC0415

                raise WebSocketDisconnect(1012)
            await send(message)

        self._closers.add(close)
        try:
            await self.app(scope, receive, tracked_send)
        finally:
            self._closers.discard(close)

    async def close_websockets(self) -> None:
        """Close each open websocket with 1012 (service restart), so its client reconnects to the plugin's new code."""
        await asyncio.gather(*(close() for close in tuple(self._closers)))


def _log_loaded_plugins(generation: PluginGeneration) -> None:
    if not generation.plugins:
        return
    logger.info("Loaded plugins", plugins=[plugin.name for plugin in generation.plugins.values()])
    for plugin in generation.plugins.values():
        if plugin.discovered_hooks:
            logger.info(
                "Discovered plugin hooks",
                plugin_name=plugin.name,
                hook_names=[_hook_display_name(hook) for hook in plugin.discovered_hooks],
            )


def _hook_display_name(callback: HookCallback) -> str:
    return cast("Any", callback).__name__


def get_configured_plugin_roots(
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[Path, ...]:
    """Resolve the enabled plugin roots for one config snapshot."""
    cache_key = _configured_plugin_root_cache_key(config, runtime_paths)
    cached = _CONFIGURED_PLUGIN_ROOT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    roots: list[Path] = []
    for plugin_entry in config.plugins:
        if not plugin_entry.enabled:
            continue
        try:
            roots.append(plugin_imports.resolve_plugin_root(plugin_entry.path, runtime_paths))
        except plugin_imports.PluginValidationError:
            continue
    configured_roots = tuple(dict.fromkeys(roots))
    if len(_CONFIGURED_PLUGIN_ROOT_CACHE) >= _CONFIGURED_PLUGIN_ROOT_CACHE_MAX_SIZE:
        _CONFIGURED_PLUGIN_ROOT_CACHE.clear()
    _CONFIGURED_PLUGIN_ROOT_CACHE[cache_key] = configured_roots
    return configured_roots


def _configured_plugin_root_cache_key(
    config: Config,
    runtime_paths: RuntimePaths,
) -> _ConfiguredPluginRootCacheKey:
    return _ConfiguredPluginRootCacheKey(
        plugin_entries=tuple((plugin_entry.path, plugin_entry.enabled) for plugin_entry in config.plugins),
        config_path=str(runtime_paths.config_path),
        config_dir=str(runtime_paths.config_dir),
        storage_root=str(runtime_paths.storage_root),
        sys_path=tuple(str(path) for path in sys.path),
    )


def _clear_configured_plugin_roots_cache() -> None:
    """Drop cached configured plugin roots after a publication."""
    _CONFIGURED_PLUGIN_ROOT_CACHE.clear()


def _cancel_module_tasks(modules: Iterable[ModuleType]) -> int:
    """Best-effort cancel the unfinished tasks the given plugin modules hold, each task once.

    A task a plugin keeps in its process state, or one level inside it as module globals are scanned, outlives reloads,
    whichever module global also holds it or its container.
    """
    kept = {
        id(task)
        for state in tuple(_PROCESS_STATE.values())
        for value in tuple(state.values())
        for task in _iter_module_tasks(value)
    }
    cancelled: dict[int, asyncio.Task[Any]] = {}
    for module in modules:
        for task in _module_tasks(module):
            if task.done() or id(task) in cancelled or id(task) in kept:
                continue
            cancelled[id(task)] = task
            _cancel_task(task)
    return len(cancelled)


def _cancel_task(task: asyncio.Task[Any]) -> None:
    loop = task.get_loop()
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is loop or loop.is_closed():
        task.cancel()
    else:
        loop.call_soon_threadsafe(task.cancel)


def _module_tasks(module: ModuleType) -> tuple[asyncio.Task[Any], ...]:
    """Return the tasks one plugin module holds in its globals or one level inside them."""
    # Loads read these globals from worker threads while the event loop changes them, so this and _iter_module_tasks copy each container before iterating.
    return tuple(task for value in tuple(vars(module).values()) for task in _iter_module_tasks(value))


def _iter_module_tasks(value: object) -> tuple[asyncio.Task[Any], ...]:
    """Return task globals or one-level container-held tasks from one module value."""
    if isinstance(value, asyncio.Task):
        return (value,)
    if isinstance(value, dict):
        values = tuple(value.values())
    elif isinstance(value, tuple | list | set):
        values = tuple(value)
    else:
        return ()
    return tuple(item for item in values if isinstance(item, asyncio.Task))


def _load_plugin_module(
    plugin: plugin_imports.PluginBase,
    module_path: Path | None,
    *,
    kind: str,
    prefix: str = PLUGIN_MODULE_PREFIX,
) -> plugin_imports.ModuleCacheEntry | None:
    """Execute one plugin module once per load, or return the instance this load already has.

    Another of the plugin's modules may have imported it already, and executing it again would leave that importer a
    copy of its own. Use Python's import name for package plugins, including when a candidate load has set aside
    the installed package. For path plugins use the supplied namespace. Only canonical loads cache modules.
    """
    if module_path is None:
        return None
    canonical = prefix == PLUGIN_MODULE_PREFIX
    import_name = plugin_imports.import_name(plugin, module_path)
    module_name = import_name or plugin_imports.module_name(plugin.name, plugin.root, module_path, prefix)
    if (loaded := _loaded_module(module_name, canonical=canonical)) is not None:
        return loaded

    prepared_module = plugin_imports.prepare_module(
        plugin.name,
        plugin.root,
        module_path,
        module_name,
        prefix,
        by_name=import_name is not None,
    )
    if prepared_module is None:
        msg = f"Failed to load plugin {kind} module: {module_path}"
        logger.error("Failed to load plugin module", path=str(module_path), kind=kind)
        raise plugin_imports.PluginValidationError(msg)
    module, previous_packages = prepared_module

    loaded_before = set(sys.modules) if canonical else set()
    try:
        # A module may provide several capabilities; whatever it registers belongs to this module.
        with plugin_module_registrations(module_name) as registrations:
            if import_name is None:
                _exec_plugin_source(module_path, module)
            else:
                module = plugin_imports.import_by_name(module)
    except BaseException as exc:
        # Its tasks go with it: once it leaves sys.modules, the failed plugin's cleanup no longer finds them.
        _cancel_module_tasks((module,))
        sys.modules.pop(module_name, None)
        plugin_imports.restore_plugin_package_chain(previous_packages)
        _raise_if_host_control_exception(exc)
        detail = plugin_imports.agno_migration_error(exc) or exc
        msg = f"Plugin {kind} module execution failed for {module_path}: {detail}"
        logger.exception("Plugin module execution failed", path=str(module_path), kind=kind, error=str(detail))
        raise plugin_imports.PluginValidationError(msg) from exc
    finally:
        if canonical:
            _ROOT_PACKAGES.update(dict.fromkeys(_root_packages(plugin.root, loaded_before), plugin.root))

    entry = plugin_imports.ModuleCacheEntry(module=module, registrations=MappingProxyType(registrations))
    if canonical:
        plugin_imports.MODULE_IMPORT_CACHE[module_name] = entry
    return entry


def _loaded_module(module_name: str, *, canonical: bool) -> plugin_imports.ModuleCacheEntry | None:
    """Return the module this load has already, whether the loader or another plugin module imported it."""
    cached = plugin_imports.MODULE_IMPORT_CACHE.get(module_name) if canonical else None
    if cached is not None:
        return cached
    imported = sys.modules.get(module_name)
    if imported is None:
        return None
    # What it registered as it executed belongs to the module that imported it.
    entry = plugin_imports.ModuleCacheEntry(module=imported, registrations=MappingProxyType({}))
    if canonical:
        plugin_imports.MODULE_IMPORT_CACHE[module_name] = entry
    return entry


def _exec_plugin_source(module_path: Path, module: ModuleType) -> None:
    with tokenize.open(str(module_path)) as source_file:
        source = source_file.read()
    code = compile(source, str(module_path), "exec", dont_inherit=True)
    exec(code, module.__dict__)  # noqa: S102 - configured plugin modules are intentionally executable code.
