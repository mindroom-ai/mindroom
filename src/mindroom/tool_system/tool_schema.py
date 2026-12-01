"""Derive a tool function's model-facing description and parameter schema from its signature and docstring.

``tool_description`` and ``tool_parameters`` derive a function's model-facing description and JSON schema from its
docstring and annotations, leaving ``Any`` and ``object`` unconstrained and keeping ``*args`` and ``**kwargs`` out of
the schema. ``validated_entrypoint`` validates a call's arguments against the annotations, coercing what pydantic can.
"""

from __future__ import annotations

import inspect
from enum import Enum
from types import NoneType, SimpleNamespace, UnionType
from typing import TYPE_CHECKING, Any, Literal, Union, cast, get_args, get_origin, get_type_hints

from docstring_parser import parse
from pydantic import BaseModel, ConfigDict, validate_call
from pydantic.experimental.arguments_schema import generate_arguments_schema

from mindroom.tool_system.authoring import forwarding_wraps, forwards_keywords

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Collection, Mapping

_JSON_TYPES = {
    "int": "integer",
    "float": "number",
    "complex": "number",
    "Decimal": "number",
    "str": "string",
    "bool": "boolean",
    "NoneType": "null",
    "list": "array",
    "tuple": "array",
    "set": "array",
    "frozenset": "array",
}
_UNNAMED_PARAMETERS = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
_OWN_VALIDATION = "__mindroom_validate_call__"
_VALIDATION_CONFIG = ConfigDict(arbitrary_types_allowed=True)
# Built once at import, which leaves pydantic no caller's namespace to keep: called inside a function, validate_call
# keeps that frame's locals to resolve forward references, and from Python 3.13 those locals are a proxy that keeps the
# frame and every frame below it alive for as long as the wrapper, and so the tool, lives. A tool's annotations resolve
# in its own module either way. Types pydantic has no schema for, such as a client object, are checked with isinstance.
_validate_call = validate_call(config=_VALIDATION_CONFIG)


def tool_description(entrypoint: Callable[..., Any]) -> str:
    """Return the description the model reads: the docstring's summary and body, without its sections."""
    docstring = inspect.getdoc(entrypoint)
    if not docstring:
        return ""
    parsed = parse(docstring)
    return "\n".join(part for part in (parsed.short_description, parsed.long_description) if part)


def tool_parameters(entrypoint: Callable[..., Any], *, filled: Collection[str] = ()) -> dict[str, Any]:
    """Return the JSON schema of ``entrypoint``'s parameters, each described by its docstring entry.

    A parameter without a default is required, and one ``filled`` names, which the framework fills, is left out. Only
    the annotations of the parameters the schema offers are read, and one of them that does not resolve raises.
    """
    signature = inspect.signature(entrypoint)
    offered = [
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind not in _UNNAMED_PARAMETERS and name not in filled
    ]
    hints = _resolved_annotations(entrypoint, offered)
    descriptions = _parameter_descriptions(entrypoint)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name in offered:
        default = signature.parameters[name].default
        if default is inspect.Parameter.empty:
            required.append(name)
        schema = _parameter_schema(hints.get(name), default=default)
        if description := descriptions.get(name):
            schema["description"] = description
        properties[name] = schema
    return {"type": "object", "properties": properties, "required": required}


def nullable_optional_parameters(entrypoint: Callable[..., Any], *, filled: Collection[str] = ()) -> frozenset[str]:
    """Return parameter names whose ``None`` branch ``tool_parameters`` omitted because their default is ``None``.

    Execution-side argument validation uses this set to keep accepting explicit JSON ``null`` for derived
    ``X | None = None`` / ``Optional[X] = None`` parameters while still rejecting ``null`` for non-nullable defaults
    and authored schemas.
    """
    signature = inspect.signature(entrypoint)
    candidates = [
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind not in _UNNAMED_PARAMETERS and name not in filled and parameter.default is None
    ]
    if not candidates:
        return frozenset()
    hints = _resolved_annotations(entrypoint, candidates)
    return frozenset(name for name in candidates if _is_nullable_optional(hints.get(name), None))


def closed_parameters(entrypoint: Callable[..., Any], parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``parameters``, an authored or derived schema for ``entrypoint``'s arguments, closed.

    A call's arguments are validated against the signature, so the schema says so up front: it requires each of its
    properties the signature gives no default, and admits no other property.
    """
    properties = parameters.get("properties") or {}
    required = [
        name
        for name, parameter in inspect.signature(entrypoint).parameters.items()
        if parameter.default is inspect.Parameter.empty and name in properties
    ]
    return {**parameters, "required": required, "additionalProperties": False}


def validated_entrypoint[F: Callable[..., Any]](entrypoint: F) -> F:
    """Return ``entrypoint`` validating each call's arguments against its annotations, coercing what pydantic can.

    An argument that does not validate raises pydantic's ``ValidationError``, whose text the model reads. A streaming
    tool stays an async generator function, so callers still recognize it as one.
    """
    validated = _validate_call(entrypoint)
    vars(validated)[_OWN_VALIDATION] = entrypoint
    if not inspect.isasyncgenfunction(entrypoint):
        return validated

    @forwarding_wraps(validated)
    async def stream(*args: object, **kwargs: object) -> AsyncIterator[object]:
        inner = validated(*args, **kwargs)
        try:
            async for item in inner:
                yield item
        finally:
            await inner.aclose()

    return cast("F", stream)


def entrypoint_keywords(entrypoint: Callable[..., Any]) -> set[str] | None:
    """Return the runtime keyword names, or None for variadic or opaque entrypoints."""
    keywords: set[str] = set()
    seen: set[int] = set()
    try:
        while id(entrypoint) not in seen:
            seen.add(id(entrypoint))
            parameters = inspect.signature(entrypoint, follow_wrapped=False).parameters.values()
            keywords.update(p.name for p in parameters if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY))
            if not any(p.kind is p.VAR_KEYWORD for p in parameters):
                return keywords
            wrapped = getattr(entrypoint, "__wrapped__", None)
            if wrapped is None:
                return None
            if getattr(entrypoint, _OWN_VALIDATION, None) is wrapped:
                if (aliases := _validation_aliases(wrapped)) is None:
                    return None
                keywords.update(aliases)
            elif not forwards_keywords(entrypoint, wrapped):
                # Unknown wrappers (including external validate_call) may consume or translate extra keywords.
                return None
            entrypoint = wrapped
    except (NameError, TypeError, ValueError):
        return None
    return None


def _validation_aliases(entrypoint: Callable[..., Any]) -> set[str] | None:
    """Read the argument schema; validate_call does not expose it on its wrapper."""
    schema = generate_arguments_schema(entrypoint, schema_type="arguments", config=_VALIDATION_CONFIG)
    if schema["type"] == "definitions":
        schema = schema["schema"]
    if schema["type"] != "arguments":
        return None
    aliases: set[str] = set()
    for parameter in schema["arguments_schema"]:
        alias = parameter.get("alias")
        if alias is None or parameter.get("mode") == "positional_only":
            continue
        if isinstance(alias, str):
            aliases.add(alias)
            continue
        paths = alias if alias and isinstance(alias[0], list) else [alias]
        for path in paths:
            if not isinstance(path, list) or len(path) != 1 or not isinstance(path[0], str):
                return None
            aliases.add(path[0])
    return aliases


def _resolved_annotations(entrypoint: Callable[..., Any], names: Collection[str]) -> dict[str, Any]:
    """Return the resolved annotations of ``entrypoint``'s parameters ``names``, leaving its other annotations unread.

    A parameter the framework fills, or a return value, may name a type its module imports only for type checking, as
    ``RunContext`` often is. ``get_type_hints`` resolves the stand-in's annotations in the module of ``entrypoint``,
    which it reaches through ``__wrapped__``, as it resolves those of ``entrypoint`` itself.
    """
    annotations = inspect.get_annotations(entrypoint)
    stand_in = SimpleNamespace(
        __wrapped__=entrypoint,
        __annotations__={name: annotations[name] for name in names if name in annotations},
    )
    return get_type_hints(stand_in)


def _parameter_descriptions(entrypoint: Callable[..., Any]) -> dict[str, str]:
    """Return each documented parameter's description, prefixed by the docstring's type for it."""
    docstring = inspect.getdoc(entrypoint)
    if not docstring:
        return {}
    descriptions: dict[str, str] = {}
    for parameter in parse(docstring).params:
        text = parameter.description or ""
        descriptions[parameter.arg_name] = f"({parameter.type_name}) {text}" if parameter.type_name else text
    return descriptions


def _is_nullable_optional(hint: object, default: object) -> bool:
    """Return whether a parameter defaults to ``None`` and has a two-member nullable union annotation."""
    if default is not None or hint is None:
        return False
    arguments = get_args(hint)
    return get_origin(hint) in (Union, UnionType) and len(arguments) == 2 and NoneType in arguments


def _parameter_schema(hint: object, *, default: object = inspect.Parameter.empty) -> dict[str, Any]:
    """Return one parameter's schema: an unannotated one takes anything, and ``X | None = None`` is ``X``'s.

    When the parameter defaults to ``None``, a two-member nullable union (``X | None``, ``Optional[X]``, or
    ``Union[X, None]``) drops the null branch and renders as ``X`` because omitting the key passes ``None``.
    Required nullable parameters (no default) and nullable parameters with a non-``None`` default (such as
    ``limit: int | None = 10``, where explicit ``null`` differs from omitting the key) keep
    ``anyOf: [X, {"type": "null"}]``, and unions with three or more members always keep ``anyOf``.
    """
    if hint is None:
        return {}
    if _is_nullable_optional(hint, default):
        hint = next(argument for argument in get_args(hint) if argument is not NoneType)
    return _schema(hint)


def _schema(hint: Any) -> dict[str, Any]:  # noqa: ANN401, PLR0911 - One branch per kind of annotation.
    """Return the JSON schema of one annotation; a bare ``typing.List`` or ``typing.Dict`` holds strings.

    ``Any`` and ``object`` take any JSON value; any other class without a JSON type renders as an object that admits no
    property.
    """
    if hint is Any or hint is object:
        return {}
    origin = get_origin(hint)
    arguments = get_args(hint)
    if origin is Literal:
        return _literal_schema(arguments)
    if origin in (list, tuple, set, frozenset):
        return {"type": "array", "items": _schema(arguments[0]) if arguments else {"type": "string"}}
    if origin is dict:
        return {
            "type": "object",
            "propertyNames": _schema(arguments[0]) if arguments else {"type": "string"},
            "additionalProperties": _schema(arguments[1]) if len(arguments) > 1 else {"type": "string"},
        }
    if origin is Union or origin is UnionType:
        return {"anyOf": [_schema(argument) for argument in arguments]}
    if isinstance(hint, type) and issubclass(hint, Enum):
        return {"type": "string", "enum": [member.value for member in hint]}
    if isinstance(hint, type) and issubclass(hint, BaseModel):
        return _inlined_model_schema(hint.model_json_schema())
    if hint is dict:
        return {"type": "object", "additionalProperties": True}
    json_type = _JSON_TYPES.get(hint.__name__, "object")
    if json_type != "object":
        return {"type": json_type}
    return {"type": "object", "properties": {}, "additionalProperties": False}


def _literal_schema(values: tuple[object, ...]) -> dict[str, Any]:
    """Return the schema of a ``Literal``: its values, typed when they share one JSON type."""
    if all(isinstance(value, str) for value in values):
        return {"type": "string", "enum": list(values)}
    if all(isinstance(value, bool) for value in values):
        return {"type": "boolean", "enum": list(values)}
    if all(isinstance(value, int) and not isinstance(value, bool) for value in values):
        return {"type": "integer", "enum": list(values)}
    return {"enum": list(values)}


def _inlined_model_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a pydantic model's JSON schema with each ``$ref`` replaced by the definition it names."""
    definitions = schema.pop("$defs", {})
    return _inlined(schema, definitions, frozenset())


def _inlined(node: Any, definitions: dict[str, Any], active: frozenset[str]) -> Any:  # noqa: ANN401 - JSON values.
    """Return ``node`` with its references inlined; a model nested in itself becomes an object of the same shape."""
    if isinstance(node, list):
        return [_inlined(item, definitions, active) for item in node]
    if not isinstance(node, dict):
        return node
    reference = node.get("$ref")
    if not isinstance(reference, str):
        return {key: _inlined(value, definitions, active) for key, value in node.items()}
    name = reference.removeprefix("#/$defs/")
    if name in active:
        return {"type": "object", "description": f"A nested {name} object of this same shape."}
    return _inlined(definitions[name], definitions, active | {name})


__all__ = [
    "closed_parameters",
    "entrypoint_keywords",
    "nullable_optional_parameters",
    "tool_description",
    "tool_parameters",
    "validated_entrypoint",
]
