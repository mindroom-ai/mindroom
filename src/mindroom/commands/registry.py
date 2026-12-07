"""Plugin command declarations and an immutable catalog for one plugin generation."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

from mindroom.commands.parsing import (
    BUILTIN_HELP_TOPICS,
    COMMAND_TYPES_AN_ENTITY_MAY_RUN_FOR_A_HUMAN,
    COMMAND_TYPES_WITH_SIDE_EFFECTS,
    CommandType,
    builtin_command_specs,
    get_command_help,
)
from mindroom.tool_system.plugin_imports import PluginValidationError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
    from collections.abc import Set as AbstractSet
    from types import ModuleType

    import structlog

    from mindroom.commands.parsing import Command
    from mindroom.plugin_context import PluginContext

    type _Handler = Callable[[CommandContext], Awaitable[str | None]]

__all__ = [
    "BUILTIN_COMMAND_REGISTRY",
    "CommandContext",
    "CommandMetadata",
    "CommandRegistry",
    "RegisteredPluginCommand",
    "command",
    "command_has_side_effects",
    "iter_module_commands",
]

_NAME = re.compile(r"[a-z][a-z0-9_-]{0,63}")
_METADATA_ATTR = "__mindroom_command_metadata__"
MAX_ALIASES = 16
MAX_SYNTAX_LENGTH = 160
MAX_DESCRIPTION_LENGTH = 300


@dataclass(frozen=True, slots=True)
class CommandMetadata:
    """The documented name, spellings, and execution policy of one command."""

    name: str
    syntax: str
    description: str
    aliases: tuple[str, ...]
    builtin: bool
    side_effects: bool
    admin_only: bool
    allow_entity_for_human: bool
    plugin_name: str | None


@dataclass(frozen=True, slots=True)
class CommandContext:
    """An authorized invocation of a plugin command in a Matrix conversation."""

    room_id: str
    thread_id: str | None
    sender_id: str
    requester_id: str
    event_id: str
    command_name: str
    args_text: str
    raw_text: str
    agent_name: str
    is_admin: bool
    logger: structlog.stdlib.BoundLogger
    plugin_context: PluginContext


@dataclass(frozen=True, slots=True)
class RegisteredPluginCommand:
    """A plugin's command declaration paired with its handler."""

    metadata: CommandMetadata
    handler: _Handler


def _command_spellings(name: str, aliases: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    if isinstance(aliases, str):
        msg = "Command aliases must be a sequence of names, not a string"
        raise TypeError(msg)
    if len(aliases) > MAX_ALIASES:
        msg = f"Command {name!r} may have at most {MAX_ALIASES} aliases"
        raise PluginValidationError(msg)
    name, *alias_names = (spelling.lower() for spelling in (name, *aliases))
    for spelling in (name, *alias_names):
        if not _NAME.fullmatch(spelling):
            msg = f"Command names and aliases must match {_NAME.pattern}: {spelling!r}"
            raise ValueError(msg)
    if len({name, *alias_names}) != 1 + len(alias_names):
        msg = f"Command {name!r} has duplicate names or aliases"
        raise ValueError(msg)
    return name, tuple(alias_names)


def command(
    name: str,
    *,
    description: str,
    syntax: str | None = None,
    aliases: Sequence[str] = (),
    side_effects: bool = False,
    admin_only: bool = False,
    allow_entity_for_human: bool = False,
) -> Callable[[_Handler], _Handler]:
    """Declare an async chat command in a plugin's tools or hooks module."""
    name, alias_names = _command_spellings(name, aliases)
    # Python str lengths count Unicode code points, as required by the catalog.
    if not description.strip() or len(description) > MAX_DESCRIPTION_LENGTH:
        msg = f"Command description must be non-empty and at most {MAX_DESCRIPTION_LENGTH} characters"
        raise ValueError(msg)
    syntax = f"/{name}" if syntax is None else syntax
    if not syntax.startswith("/") or len(syntax) > MAX_SYNTAX_LENGTH:
        msg = f"Command syntax must start with '/' and be at most {MAX_SYNTAX_LENGTH} characters"
        raise ValueError(msg)
    metadata = CommandMetadata(
        name,
        syntax,
        description.strip(),
        alias_names,
        False,
        side_effects,
        admin_only,
        allow_entity_for_human,
        None,
    )

    def decorator(handler: _Handler) -> _Handler:
        if not inspect.iscoroutinefunction(handler):
            msg = f"Command handler for {name!r} must be async"
            raise TypeError(msg)
        try:
            inspect.signature(handler).bind(object())
        except TypeError as exc:
            msg = f"Command handler for {name!r} must accept a single positional CommandContext"
            raise TypeError(msg) from exc
        setattr(handler, _METADATA_ATTR, metadata)
        return handler

    return decorator


def iter_module_commands(*modules: ModuleType, plugin_name: str | None = None) -> tuple[RegisteredPluginCommand, ...]:
    """Discover decorated handlers once each, even when bound under several names or in both modules."""
    found: dict[int, RegisteredPluginCommand] = {}
    for module in modules:
        for value in vars(module).values():
            if id(value) not in found and isinstance(metadata := getattr(value, _METADATA_ATTR, None), CommandMetadata):
                found[id(value)] = RegisteredPluginCommand(
                    replace(metadata, plugin_name=plugin_name),
                    cast("_Handler", value),
                )
    return tuple(found.values())


_BUILTINS = tuple(
    CommandMetadata(
        spec.name,
        spec.syntax,
        spec.description,
        spec.aliases,
        True,
        spec.type in COMMAND_TYPES_WITH_SIDE_EFFECTS,
        spec.type in {CommandType.RELOAD_PLUGINS, CommandType.CONFIG},
        spec.type in COMMAND_TYPES_AN_ENTITY_MAY_RUN_FOR_A_HUMAN,
        None,
    )
    for spec in builtin_command_specs()
)


def _collision_key(spelling: str) -> str:
    return spelling.lower().replace("-", "").replace("_", "")


def _owner(metadata: CommandMetadata) -> str:
    return f"built-in /{metadata.name}" if metadata.builtin else f"plugin {metadata.plugin_name!r} /{metadata.name}"


@dataclass(frozen=True, slots=True, init=False, eq=False)
class CommandRegistry:
    """One generation's built-ins and loaded plugin commands; compilation rejects ambiguous spellings."""

    _plugins: tuple[RegisteredPluginCommand, ...]
    _by_spelling: Mapping[str, RegisteredPluginCommand]

    def __init__(self, plugins: Iterable[RegisteredPluginCommand] = ()) -> None:
        ordered = tuple(sorted(plugins, key=lambda item: item.metadata.name))
        owners = {_collision_key(topic): f"built-in help topic /{topic}" for topic in sorted(BUILTIN_HELP_TOPICS)}
        owners.update(
            (_collision_key(token), _owner(item)) for item in _BUILTINS for token in (item.name, *item.aliases)
        )
        by_spelling: dict[str, RegisteredPluginCommand] = {}
        for item in ordered:
            metadata = item.metadata
            owner = _owner(metadata)
            spellings = (metadata.name, *metadata.aliases)
            for spelling in spellings:
                if (other := owners.get(_collision_key(spelling))) is not None:
                    msg = f"Command spelling /{spelling} in {owner} collides with {other}"
                    raise PluginValidationError(msg)
            owners.update((_collision_key(token), owner) for token in spellings)
            by_spelling.update((token, item) for token in spellings)
        object.__setattr__(self, "_plugins", ordered)
        object.__setattr__(self, "_by_spelling", MappingProxyType(by_spelling))

    def for_plugins(self, plugin_names: AbstractSet[str]) -> CommandRegistry:
        """Limit the catalog to the loaded plugins an invocation's config enables."""
        selected = tuple(item for item in self._plugins if item.metadata.plugin_name in plugin_names)
        return self if selected == self._plugins else CommandRegistry(selected)

    def match_plugin_command(self, command_token: str) -> RegisteredPluginCommand | None:
        """Look up a canonical name or declared alias (without a '/' or '!' prefix)."""
        return self._by_spelling.get(command_token.lower())

    def canonical_plugin_name(self, command_token: str) -> str | None:
        """Look up just the canonical name, the only plugin fact the parser needs."""
        item = self.match_plugin_command(command_token)
        return item.metadata.name if item is not None else None

    def format_help(self, topic: str | None = None) -> str:
        """Format built-in help, including the plugin index or an individual plugin command's help."""
        topic = topic.strip().lstrip("/!").lower() if topic else None
        if topic in BUILTIN_HELP_TOPICS:
            return get_command_help(topic)
        if topic and (item := self.match_plugin_command(topic)) is not None:
            metadata = item.metadata
            text = f"`{metadata.syntax}` - {metadata.description}"
            if metadata.aliases:
                text += "\n\nAliases: " + ", ".join(f"`/{alias}`" for alias in metadata.aliases)
            if metadata.admin_only:
                text += "\n\nPlatform administrators only."
            return text
        return get_command_help(
            plugin_entries=tuple(f"- `{item.metadata.syntax}` - {item.metadata.description}" for item in self._plugins),
        )

    def catalog_entries(self) -> tuple[dict[str, object], ...]:
        """Copy the public v1 discovery entries in deterministic help order."""
        return tuple(
            {
                "name": item.name,
                "syntax": item.syntax,
                "description": item.description,
                "builtin": item.builtin,
                "aliases": list(item.aliases),
            }
            for item in (*_BUILTINS, *(plugin.metadata for plugin in self._plugins))
        )

    def catalog_revision(self) -> str:
        """Identify this catalog by its canonical wire content, not by callback identities."""
        content = json.dumps(self.catalog_entries(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(content).hexdigest()[:16]


def command_has_side_effects(parsed: Command, registry: CommandRegistry) -> bool:
    """Whether a command must be checkpointed before execution and again before delivering its result."""
    if parsed.type is CommandType.PLUGIN:
        item = registry.match_plugin_command(parsed.args["name"])
        return item is not None and item.metadata.side_effects
    return parsed.type in COMMAND_TYPES_WITH_SIDE_EFFECTS


BUILTIN_COMMAND_REGISTRY = CommandRegistry()
