"""Automation definitions: the `@automation` decorator, discovery in plugin modules, and the compiled catalog."""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol

from mindroom.config.automations import BUILTIN_AUTOMATION_NAMES
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from types import ModuleType

    from mindroom.automations.steps import Ask, AutomationContext
    from mindroom.config.main import Config
    from mindroom.config.plugin import PluginEntryConfig

    type CheckFn = Callable[[AutomationContext], Ask | None]

_logger = get_logger(__name__)
_NAME = re.compile(r"[a-z][a-z0-9_]*")
_METADATA_ATTR = "__mindroom_automation__"


@dataclass(frozen=True)
class _AutomationMetadata:
    name: str
    requires_file_memory: bool


def automation(name: str, *, requires_file_memory: bool = False) -> Callable[[CheckFn], CheckFn]:
    """Mark a synchronous check as the automation ``name``, which agents enable under ``automations:``."""
    if not _NAME.fullmatch(name):
        msg = f"Automation name must match [a-z][a-z0-9_]*: {name!r}"
        raise ValueError(msg)

    def decorator(check: CheckFn) -> CheckFn:
        if inspect.iscoroutinefunction(check):
            msg = f"Automation check {name!r} must be synchronous; it already runs off the event loop"
            raise TypeError(msg)
        setattr(check, _METADATA_ATTR, _AutomationMetadata(name, requires_file_memory))
        return check

    return decorator


def _metadata(check: object) -> _AutomationMetadata | None:
    metadata = getattr(check, _METADATA_ATTR, None)
    return metadata if isinstance(metadata, _AutomationMetadata) else None


def _automation_name(check: object) -> str | None:
    """Return the automation name a check was registered under, or None for an undecorated value."""
    metadata = _metadata(check)
    return metadata.name if metadata is not None else None


def iter_module_automations(module: ModuleType) -> list[CheckFn]:
    """Return every decorated check defined on one module, once each."""
    found: dict[int, CheckFn] = {}
    for value in vars(module).values():
        if _metadata(value) is not None:
            found.setdefault(id(value), value)
    return list(found.values())


class _AutomationPlugin(Protocol):
    """The loaded-plugin fields compilation reads."""

    @property
    def name(self) -> str: ...

    @property
    def entry_config(self) -> PluginEntryConfig: ...

    @property
    def discovered_automations(self) -> tuple[CheckFn, ...]: ...


@dataclass(frozen=True)
class AutomationDefinition:
    """One registered automation: its check, its needs, and the settings of the plugin it came from."""

    name: str
    check: CheckFn
    requires_file_memory: bool
    settings: Mapping[str, Any] = field(default_factory=dict)


def automation_definition(
    check: CheckFn,
    settings: Mapping[str, Any] = MappingProxyType({}),
) -> AutomationDefinition:
    """Build an automation definition from a decorated check and its plugin settings."""
    metadata = _metadata(check)
    assert metadata is not None
    return AutomationDefinition(metadata.name, check, metadata.requires_file_memory, dict(settings))


@dataclass(frozen=True)
class AutomationCatalog:
    """The automations loaded plugins provide and the names registered more than once."""

    plugin_definitions: Mapping[str, AutomationDefinition] = field(default_factory=dict)
    collisions: tuple[str, ...] = ()

    def get(self, name: str) -> AutomationDefinition | None:
        """Return the plugin definition for ``name``, or None when no loaded plugin provides it."""
        return self.plugin_definitions.get(name)

    def _is_provided(self, name: str) -> bool:
        """Return whether ``name`` is a built-in automation or provided by a loaded plugin."""
        return name in BUILTIN_AUTOMATION_NAMES or name in self.plugin_definitions


def compile_automations(plugins: Iterable[_AutomationPlugin]) -> AutomationCatalog:
    """Compile every plugin automation; the first registration of a name wins and built-in names are reserved."""
    definitions: dict[str, AutomationDefinition] = {}
    collisions: set[str] = set()
    for plugin in plugins:
        for check in plugin.discovered_automations:
            name = _automation_name(check)
            if name is None:
                continue
            if name in BUILTIN_AUTOMATION_NAMES or name in definitions:
                _logger.warning(
                    "Automation name already registered; this one is ignored",
                    automation=name,
                    plugin=plugin.name,
                )
                collisions.add(name)
                continue
            definitions[name] = automation_definition(check, plugin.entry_config.settings)
    return AutomationCatalog(definitions, tuple(sorted(collisions)))


def automation_reference_errors(config: Config, catalog: AutomationCatalog) -> list[str]:
    """Return one message per configured automation nothing provides, and per name registered more than once."""
    listed = [("defaults.automations", entry.name) for entry in config.defaults.automations]
    for agent_name, agent in config.agents.items():
        listed += [(f"agents.{agent_name}.automations", entry.name) for entry in agent.automations or []]
    errors = [
        f"{where}: {name!r} is not provided by any loaded plugin"
        for where, name in listed
        if not catalog._is_provided(name)
    ]
    errors += [f"automation {name!r} is registered more than once" for name in catalog.collisions]
    return errors


__all__ = [
    "AutomationCatalog",
    "AutomationDefinition",
    "automation",
    "automation_definition",
    "automation_reference_errors",
    "compile_automations",
    "iter_module_automations",
]
