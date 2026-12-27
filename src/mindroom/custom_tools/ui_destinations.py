"""Validate and search the public destination catalog exported by MindRoom Chat."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from functools import cache
from importlib.resources import files
from ipaddress import IPv4Address
from typing import TYPE_CHECKING, Annotated, Literal
from urllib.parse import quote, urlencode, urlsplit

from pydantic import Field, TypeAdapter

from mindroom.matrix.ui_destination_links import (
    UI_DESTINATION_SCHEME,
    is_mindroom_ui_href,
    is_ui_destination_id,
    valid_ui_destination_params,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "ValidatedDestination",
    "search_ui_destinations",
    "settings_destination_call",
    "ui_settings_sections",
    "validate_ui_destination",
]

_SCOPE = Literal["global", "room"]
_PLATFORM = Literal["web", "desktop", "ios", "android"]
_LEGACY_ACTION = Literal["open_settings", "open_panel", "show_computer"]
_TITLE = Annotated[str, Field(min_length=1)]
_CATALOG_FILE = "ui_destinations_catalog_v1.json"
# Public paths or camelCase setting IDs should match common natural-language searches.
_WORD_BREAK = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|[^\w]+|_")
_PLUGIN_PLACEHOLDER = re.compile(r"\{([A-Za-z][A-Za-z0-9]*)\}")
_SERVER_ORIGIN = re.compile(r"https?://(?:[\w.-]+|\[[0-9A-Fa-f:.]+\])(?::[0-9]+)?/?")


@dataclass(frozen=True)
class _EnumBy:
    param: str
    values: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class _ParamSpec:
    name: str
    required: bool
    description: str
    enum: tuple[str, ...] | None = None
    pattern: str | None = None
    enum_by: _EnumBy | None = None

    def accepts(self, value: str, params: Mapping[str, str]) -> bool:
        allowed = self.enum
        if self.enum_by is not None and (key := params.get(self.enum_by.param)) is not None:
            allowed = self.enum_by.values.get(key, allowed)
        return (
            (allowed is None or value in allowed)
            and (self.pattern is None or re.fullmatch(self.pattern, value) is not None)
            and (self.name != "server" or _is_server_origin(value))
        )


@dataclass(frozen=True)
class _Availability:
    platforms: tuple[_PLATFORM, ...]
    requires: tuple[str, ...]


@dataclass(frozen=True)
class _WireFallback:
    legacy_action: _LEGACY_ACTION
    legacy_field: Literal["section", "panel"] | None = None
    legacy_value: str | None = None


@dataclass(frozen=True)
class _OptionalTail:
    max: Annotated[int, Field(ge=1, le=3)]
    pattern: str


@dataclass(frozen=True)
class _Declaration:
    id: str
    kind: str
    scope: _SCOPE
    title: _TITLE
    description: str
    keywords: tuple[str, ...]
    auto_openable: bool
    params: tuple[_ParamSpec, ...]
    availability: _Availability

    def allows(self, params: Mapping[str, str]) -> bool:
        specs = {spec.name: spec for spec in self.params}
        return all(key in specs and specs[key].accepts(value, params) for key, value in params.items()) and all(
            not spec.required or spec.name in params for spec in self.params
        )


@dataclass(frozen=True)
class _DestinationEntry(_Declaration):
    target_destination: str
    aliases: tuple[str, ...]
    url: str
    fixed_params: dict[str, str] = field(default_factory=dict)
    advanced: bool = False
    wire: _WireFallback | None = None


@dataclass(frozen=True)
class _DestinationPattern(_Declaration):
    url_template: str
    segments: dict[str, str]
    optional_tail_segments: _OptionalTail | None = None

    def matches(self, destination: str) -> bool:
        prefix = self.id.split("/")
        path = destination.split("/")
        if len(path) < len(prefix):
            return False
        for template, value in zip(prefix, path, strict=False):
            if variable := _PLUGIN_PLACEHOLDER.fullmatch(template):
                if re.fullmatch(self.segments[variable[1]], value, re.ASCII) is None:
                    return False
            elif template != value:
                return False
        tail = path[len(prefix) :]
        if not tail:
            return True
        spec = self.optional_tail_segments
        return spec is not None and len(tail) <= spec.max and all(re.fullmatch(spec.pattern, value) for value in tail)


@dataclass(frozen=True)
class _Catalog:
    schema_version: Literal[1]
    scheme: Literal["mindroom://ui/"]
    destinations: tuple[_DestinationEntry, ...]
    patterns: tuple[_DestinationPattern, ...]


@dataclass(frozen=True)
class ValidatedDestination:
    """An auto-openable destination, normalized against the public schema, not the user's local state."""

    destination: str
    params: dict[str, str]
    title: str
    scope: _SCOPE
    aliases: tuple[str, ...] = ()
    wire: _WireFallback | None = None

    @property
    def legacy_tool(self) -> Literal["open_settings", "open_panel"] | None:
        """Which legacy tool's restrictions also apply to this destination."""
        if self.destination == "settings" or self.destination.startswith("settings/"):
            return "open_settings"
        if self.destination.startswith("room/panel/"):
            return "open_panel"
        return None


def _is_server_origin(value: str) -> bool:
    if _SERVER_ORIGIN.fullmatch(value) is None:
        return False
    try:
        # urlsplit validates bracketed IPv6 hosts; reading .port also verifies its range.
        origin = urlsplit(value)
        port = origin.port
        if (host := origin.hostname) and ":" not in host:
            ascii_host = host.encode("idna").decode("ascii").removesuffix(".")
            # Verify punycoded labels too; the encoder passes ASCII through unchanged.
            ascii_host.encode("ascii").decode("idna")
            last_label = ascii_host.rsplit(".", 1)[-1]
            if last_label.isdecimal() or re.fullmatch(r"0x[0-9a-f]*", last_label):
                # Browsers treat numeric-ending hosts as IPv4. Require unambiguous dotted decimal.
                IPv4Address(ascii_host)
    except ValueError:
        return False
    return port is None or 0 <= port <= 65535


def _format_url(destination: str, params: Mapping[str, str]) -> str:
    query = urlencode(sorted(params.items()), quote_via=quote)
    return f"{UI_DESTINATION_SCHEME}{destination}" + (f"?{query}" if query else "")


def _parse_catalog(source: str) -> _Catalog:
    """Read a v1 export and reject ambiguous paths, broken patterns, or invalid wire declarations."""
    catalog = TypeAdapter(_Catalog).validate_json(source, strict=True)
    ids: set[str] = set()
    bases = {entry.id: entry for entry in catalog.destinations if not entry.fixed_params}
    for declaration in (*catalog.destinations, *catalog.patterns):
        _check_parameter_specs(declaration)
        if isinstance(declaration, _DestinationEntry):
            _check_entry(declaration, bases)
            keys = (declaration.id, *declaration.aliases)
        else:
            _check_pattern(declaration)
            keys = (declaration.id,)
        for key in keys:
            if key in ids:
                msg = f"Duplicate destination or alias: {key}"
                raise ValueError(msg)
            ids.add(key)
    return catalog


def _check_parameter_specs(declaration: _Declaration) -> None:
    specs = {spec.name: spec for spec in declaration.params}
    room_scope = declaration.scope == "room"
    if (
        len(specs) != len(declaration.params)
        or room_scope != declaration.id.startswith("room/")
        or (room_scope and not {"room", "thread"} <= specs.keys())
    ):
        msg = f"Invalid parameter declarations for {declaration.id}"
        raise ValueError(msg)
    try:
        for spec in declaration.params:
            if condition := spec.enum_by:
                sibling = specs.get(condition.param)
                if (
                    sibling is None
                    or sibling is spec
                    or sibling.enum is None
                    or spec.enum is None
                    or not condition.values.keys() <= set(sibling.enum)
                    or any(not set(allowed) <= set(spec.enum) for allowed in condition.values.values())
                ):
                    msg = f"Invalid conditional enum for {declaration.id}: {spec.name}"
                    raise ValueError(msg)
            if spec.pattern is not None:
                re.compile(spec.pattern)
        if isinstance(declaration, _DestinationPattern):
            for pattern in declaration.segments.values():
                re.compile(pattern)
            if tail := declaration.optional_tail_segments:
                re.compile(tail.pattern)
    except re.PatternError as exc:
        msg = f"Invalid pattern for {declaration.id}"
        raise ValueError(msg) from exc


def _check_entry(entry: _DestinationEntry, bases: Mapping[str, _DestinationEntry]) -> None:
    base = bases.get(entry.target_destination)
    if (
        base is None
        or entry.url != UI_DESTINATION_SCHEME + entry.id
        or not is_mindroom_ui_href(entry.url)
        # Compare to the link produced from the actual inputs rather than trusting a copied URL.
        or entry.url != _format_url(entry.target_destination, entry.fixed_params)
        or not all(is_ui_destination_id(alias) for alias in entry.aliases)
        or (
            entry.fixed_params
            and (
                entry.aliases
                or entry.wire
                or not base.allows(entry.fixed_params)
                or not entry.allows(entry.fixed_params)
            )
        )
    ):
        msg = f"Invalid catalog entry: {entry.id}"
        raise ValueError(msg)
    if (wire := entry.wire) is not None:
        match wire.legacy_action:
            case "open_settings":
                valid = (
                    entry.id.startswith("settings/")
                    and wire.legacy_field == "section"
                    and (f"settings/{wire.legacy_value}" in (entry.id, *entry.aliases))
                )
            case "open_panel":
                valid = wire.legacy_field == "panel" and entry.id == f"room/panel/{wire.legacy_value}"
            case "show_computer":
                valid = entry.id == "room/panel/computer" and wire.legacy_field is None and wire.legacy_value is None
        if not valid:
            msg = f"Invalid wire fallback for {entry.id}"
            raise ValueError(msg)


def _check_pattern(pattern: _DestinationPattern) -> None:
    variables = [match[1] for part in pattern.id.split("/") if (match := _PLUGIN_PLACEHOLDER.fullmatch(part))]
    longest_id = _PLUGIN_PLACEHOLDER.sub("x", pattern.id)
    if tail := pattern.optional_tail_segments:
        longest_id += "/x" * tail.max
    if (
        not variables
        or sorted(variables) != sorted(pattern.segments)
        or not is_ui_destination_id(longest_id)
        or pattern.url_template != UI_DESTINATION_SCHEME + pattern.id
    ):
        msg = f"Invalid destination template: {pattern.id}"
        raise ValueError(msg)


@cache
def _load_catalog() -> _Catalog:
    """Load the wheel's checked-in static data once, with no access to a client or network."""
    resource = files("mindroom.custom_tools").joinpath(_CATALOG_FILE)
    return _parse_catalog(resource.read_text(encoding="utf-8"))


def ui_settings_sections() -> list[str]:
    """List open_settings section values, including aliases but not focused tiles."""
    return sorted(
        destination.removeprefix("settings/")
        for entry in _load_catalog().destinations
        if entry.auto_openable and not entry.fixed_params
        for destination in (entry.id, *entry.aliases)
        if destination.startswith("settings/")
    )


def settings_destination_call(section: str, setting: object = None) -> tuple[str, dict[str, object] | None]:
    """Project the legacy Settings wrapper's arguments into the destination catalog."""
    return f"settings/{section}", {"setting": setting} if setting is not None else None


def _active_settings_target(catalog: _Catalog, params: Mapping[str, str]) -> str:
    if not params:
        # An active request needs a definite page, not the client's last-viewed Settings section.
        return "settings/general"
    # Use the focused tile's owning page only for an exact match; otherwise validate against the root.
    return next(
        (
            entry.target_destination
            for entry in catalog.destinations
            if entry.kind == "setting" and entry.fixed_params == params
        ),
        "settings",
    )


def validate_ui_destination(destination: object, params: object = None) -> ValidatedDestination:
    """Validate tool arguments and resolve a target; client-specific availability is checked in Chat."""
    if not is_ui_destination_id(destination):
        msg = "Use a destination ID from find_ui, not a URL."
        raise ValueError(msg)
    if params is not None and (not isinstance(params, dict) or not valid_ui_destination_params(params)):
        msg = "Use at most eight bounded string parameters."
        raise ValueError(msg)
    values: dict[str, str] = dict(params) if params is not None else {}
    catalog = _load_catalog()
    if destination == "settings":
        destination = _active_settings_target(catalog, values)
    for entry in catalog.destinations:
        if not entry.fixed_params and (destination == entry.id or destination in entry.aliases):
            _validate_params(entry, values)
            focus = next(
                (
                    candidate
                    for candidate in catalog.destinations
                    if candidate.target_destination == entry.id
                    and candidate.fixed_params
                    and candidate.fixed_params.items() <= values.items()
                ),
                None,
            )
            if focus is not None and not focus.auto_openable:
                msg = "This setting can only be opened with a link."
                raise ValueError(msg)
            return ValidatedDestination(
                entry.target_destination,
                values,
                focus.title if focus is not None else entry.title,
                entry.scope,
                entry.aliases,
                # A legacy open_settings action cannot focus a specific setting.
                entry.wire if "setting" not in values else None,
            )
    for pattern in catalog.patterns:
        if pattern.matches(destination):
            _validate_params(pattern, values)
            return ValidatedDestination(destination, values, f"{pattern.title} ({destination})", pattern.scope)
    msg = "Unknown destination; use find_ui to discover supported destinations."
    raise ValueError(msg)


def _validate_params(entry: _Declaration, params: Mapping[str, str]) -> None:
    if not entry.auto_openable:
        msg = "This destination can only be opened with a link."
        raise ValueError(msg)
    if not entry.allows(params):
        msg = "Invalid destination parameters; use the parameter names and values from find_ui."
        raise ValueError(msg)


def _words(text: str) -> str:
    return " ".join(part.casefold() for part in _WORD_BREAK.split(text) if part)


def _rank(declaration: _Declaration, query: str) -> int:
    if not query:
        return 1
    title = _words(declaration.title)
    key = _words(declaration.id)
    aliases = declaration.aliases if isinstance(declaration, _DestinationEntry) else ()
    if query in {title, key} or any(query == _words(alias) for alias in aliases):
        return 5
    if query in title or query in key:
        return 4
    synonyms = " ".join((*declaration.keywords, *aliases, declaration.kind))
    primary = f"{title} {key} {_words(synonyms)}"
    terms = query.split()
    if all(term in primary for term in terms):
        return 3
    texts = f"{primary} {_words(declaration.description)}"
    return 2 if all(term in texts for term in terms) else 0


def _search_metadata(entry: _Declaration) -> dict[str, object]:
    return {
        "kind": entry.kind,
        "scope": entry.scope,
        "title": entry.title,
        "description": entry.description,
        "availability": {
            "platforms": entry.availability.platforms,
            "requires": entry.availability.requires,
        },
        "auto_openable": entry.auto_openable,
        "params": [{key: value for key, value in asdict(spec).items() if value is not None} for spec in entry.params],
    }


def search_ui_destinations(
    query: str = "",
    *,
    kind: str | None = None,
    limit: int = 10,
    room_id: str | None = None,
    thread_id: str | None = None,
) -> dict[str, object]:
    """Return a bounded list of copyable Markdown links and optional enabled-plugin templates."""
    catalog = _load_catalog()
    words = _words(query)
    ranked = [
        (score, entry)
        for entry in (*catalog.destinations, *catalog.patterns)
        if (kind is None or entry.kind == kind) and (score := _rank(entry, words))
    ]
    ranked.sort(key=lambda item: (-item[0], item[1].id))
    results: list[dict[str, object]] = []
    patterns: list[dict[str, object]] = []
    for _, entry in ranked[: max(1, min(limit, 25))]:
        metadata = _search_metadata(entry)
        if isinstance(entry, _DestinationPattern):
            metadata.update(url_template=entry.url_template, segments=entry.segments.copy())
            if entry.optional_tail_segments is not None:
                metadata["optional_tail_segments"] = asdict(entry.optional_tail_segments)
            patterns.append(metadata)
            continue
        params = dict(entry.fixed_params)
        if entry.scope == "room" and room_id is not None:
            bound = {"room": room_id}
            if thread_id is not None:
                bound["thread"] = thread_id
            candidate = params | bound
            if valid_ui_destination_params(candidate) and entry.allows(candidate):
                params = candidate
        url = _format_url(entry.target_destination, params)
        label = re.sub(r"([\\\[\]])", r"\\\1", entry.title)
        metadata.update(
            destination=entry.target_destination,
            fixed_params=params,
            url=url,
            markdown=f"[{label}]({url})",
        )
        if entry.advanced:
            metadata["advanced"] = True
        results.append(metadata)
    return {"results": results, "patterns": patterns}
