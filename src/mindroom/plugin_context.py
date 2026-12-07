"""A plugin's own settings, state directory, and config, for its HTTP routes and tools."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.plugin_identity import plugin_state_root
from mindroom.tool_system.plugins import PluginInactiveError, config_plugins

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.config.plugin import PluginEntryConfig
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.plugins import ConfigPlugins

__all__ = ["PluginContext", "build_plugin_context", "current_plugin_context"]


@dataclass(frozen=True, eq=False)
class PluginContext:
    """One plugin's view of the config a route or tool call runs under.

    ``settings``, ``config``, and ``state_root`` raise ``PluginInactiveError`` once the current config no longer loads
    the plugin, so a context held across a reload that disables or removes it fails closed.
    """

    plugin_name: str
    runtime_paths: RuntimePaths
    _config: Config = field(repr=False)
    _settings: Mapping[str, Any] = field(repr=False)
    # The config the runtime serves now for ``runtime_paths``, or None when it serves none for them.
    _current_config: Callable[[], Config | None] = field(repr=False)
    _pinned_plugins: ConfigPlugins | None = field(default=None, repr=False)

    @property
    def settings(self) -> Mapping[str, Any]:
        """A read-only mapping of the plugin entry's ``settings`` in ``config``; nested values are this context's copy."""
        self._require_active()
        return self._settings

    @property
    def config(self) -> Config:
        """The config this context was made under."""
        self._require_active()
        return self._config

    @property
    def state_root(self) -> Path:
        """The plugin's own state directory under the storage root, created at mode 0700 on first use."""
        self._require_active()
        return plugin_state_root(self.runtime_paths.storage_root, self.plugin_name)

    def is_active(self) -> bool:
        """Return whether the current config still loads this plugin."""
        config = self._current_config()
        plugins = self._pinned_plugins if config is self._config else None
        return _entry(self.plugin_name, config, self.runtime_paths, plugins=plugins) is not None

    def _require_active(self) -> None:
        if not self.is_active():
            raise PluginInactiveError(self.plugin_name)


def _entry(
    plugin_name: str,
    config: Config | None,
    runtime_paths: RuntimePaths,
    *,
    plugins: ConfigPlugins | None,
) -> PluginEntryConfig | None:
    if config is None:
        return None
    view = plugins if plugins is not None else config_plugins(config, runtime_paths)
    return view.plugin_entry(plugin_name)


def build_plugin_context(
    plugin_name: str,
    config: Config | None,
    runtime_paths: RuntimePaths,
    current_config: Callable[[], Config | None],
    *,
    plugins: ConfigPlugins | None = None,
    pin_generation: bool = False,
) -> PluginContext:
    """Build a context from ``config`` and its plugin view; only detached invocations pin the liveness check."""
    entry = _entry(plugin_name, config, runtime_paths, plugins=plugins)
    if config is None or entry is None:
        raise PluginInactiveError(plugin_name)
    # A copy, so a write to a nested value reaches neither another context nor the config.
    settings = MappingProxyType(copy.deepcopy(entry.settings))
    pinned_plugins = plugins if pin_generation else None
    return PluginContext(plugin_name, runtime_paths, config, settings, current_config, pinned_plugins)


def current_plugin_context(plugin_name: str) -> PluginContext:
    """Return ``plugin_name``'s context for the current conversation or detached tool call."""
    if (runtime := get_tool_runtime_context()) is not None:
        return build_plugin_context(
            plugin_name,
            runtime.config,
            runtime.runtime_paths,
            lambda: runtime.current_config,
            plugins=runtime.plugins,
        )
    if (detached := get_detached_requester_context()) is not None:
        return build_plugin_context(
            plugin_name,
            detached.config,
            detached.runtime_paths,
            detached.config_provider,
            plugins=detached.plugins,
            pin_generation=True,
        )
    msg = (
        "current_plugin_context() needs a tool call in a Matrix conversation, a mapped /v1 request"
        " (API key mapped to a user), or a headless run"
    )
    raise RuntimeError(msg)
