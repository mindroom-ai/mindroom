"""Shared helpers for native MindRoom toolkits."""

from __future__ import annotations

import json
import re
import tokenize
from dataclasses import replace
from enum import Enum
from io import StringIO
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import httpx

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    from duckdb import Statement

    from mindroom.tool_system.tool_function import ToolFunction

__all__ = [
    "UNSET",
    "NativeStatusError",
    "UnsetType",
    "error_json",
    "escape_sql_literal",
    "first_sql_statement",
    "format_http_error",
    "format_tabular_rows",
    "json_dumps",
    "prepare_python_code",
    "quote_sql_identifier",
    "reject_unexpected_args",
    "require_enabled_action",
    "require_non_blank_text",
    "require_non_empty",
    "resolve_bool_toggle",
    "resolve_toggle",
    "restrict_actions",
    "safe_host_label",
    "safe_path_segment",
    "status_error_json",
    "unexpected_action_args_error",
    "validate_action_params",
]


class UnsetType(Enum):
    """Sentinel distinguishing omitted constructor arguments from explicit ``None``."""

    UNSET = "UNSET"


# Typed as ``Any`` so both ``bool | None = UNSET`` and ``bool | None | UnsetType = UNSET`` typecheck cleanly.
UNSET: Any = UnsetType.UNSET
_HOST_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_PYTHON_LITERAL_NAMES = {"true", "false", "none"}


def resolve_bool_toggle(value: bool | None | UnsetType, *, default: bool) -> bool:
    """Return ``default`` when omitted, ``False`` on explicit ``None``, otherwise ``bool(value)``."""
    if value is UNSET:
        return default
    return bool(value)


def resolve_toggle(
    value: bool | None | UnsetType,
    *,
    default: bool,
    enable_all: bool = False,
) -> bool:
    """Resolve a boolean toggle without letting explicit ``None`` silently enable a tool."""
    if value is None:
        return False
    if enable_all:
        return True
    if value is UNSET:
        return default
    return bool(value)


def restrict_actions(
    function: ToolFunction,
    allowed_actions: Sequence[str],
    *,
    action_fields: Mapping[str, str] | None = None,
    common_fields: Sequence[str] = (),
) -> ToolFunction:
    """Narrow an action-dispatched tool function's schema and docstring bullets to ``allowed_actions``.

    Preserves the function's declared ``action`` enum order and returns ``function`` unchanged when all
    declared actions remain allowed. When ``action_fields`` is ``None``, only the ``action`` enum and
    ``- `<action>`: ...`` docstring bullets are narrowed; when provided, ``properties`` and ``required``
    are also pruned to ``action``, ``common_fields``, and the fields declared for allowed actions.
    """
    properties = function.parameters.get("properties")
    if not isinstance(properties, dict) or "action" not in properties:
        return function

    current_enum = properties["action"].get("enum")
    if isinstance(current_enum, list):
        allowed_set = set(allowed_actions)
        ordered_allowed = [action for action in current_enum if action in allowed_set]
        if len(ordered_allowed) < len(allowed_set):
            current_set = set(current_enum)
            ordered_allowed.extend(dict.fromkeys(action for action in allowed_actions if action not in current_set))
        if ordered_allowed == current_enum:
            return function
    else:
        ordered_allowed = list(allowed_actions)

    updated_properties = dict(properties)
    action_property = {**updated_properties["action"], "enum": ordered_allowed}
    if "default" in action_property and action_property["default"] not in ordered_allowed:
        if ordered_allowed:
            action_property["default"] = ordered_allowed[0]
        else:
            action_property.pop("default", None)
    updated_properties["action"] = action_property
    if action_fields is not None:
        keep = {
            "action",
            *common_fields,
            *(field for action in ordered_allowed for field in action_fields.get(action, "").split()),
        }
        updated_properties = {name: value for name, value in updated_properties.items() if name in keep}

    description = function.description
    if description is not None:
        description = "\n".join(
            line
            for line in description.splitlines()
            if not line.startswith("- `") or any(f"`{action}`" in line.partition(":")[0] for action in ordered_allowed)
        )

    parameters = {**function.parameters, "properties": updated_properties}
    if action_fields is not None and "required" in parameters:
        parameters["required"] = [name for name in parameters["required"] if name in updated_properties]
    return replace(function, description=description, parameters=parameters)


def format_tabular_rows(
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    *,
    empty_message: str | None = None,
) -> str:
    """Format query columns and rows as CSV-like text."""
    if not rows and empty_message is not None:
        return empty_message
    header = ",".join(columns)
    data = "\n".join(",".join(str(cell) for cell in row) for row in rows)
    return f"{header}\n{data}"


def quote_sql_identifier(identifier: str) -> str:
    """Quote a SQL identifier or dot-separated qualified identifier safely."""
    stripped = identifier.strip()
    if not stripped or "\x00" in stripped:
        msg = f"Invalid SQL identifier: {identifier!r}"
        raise ValueError(msg)
    parts = stripped.split(".")
    if any(not part for part in parts):
        msg = f"Invalid SQL identifier: {identifier!r}"
        raise ValueError(msg)
    return ".".join('"' + part.replace('"', '""') + '"' for part in parts)


def escape_sql_literal(value: str) -> str:
    """Escape a string for single-quoted SQL literals while rejecting NUL bytes."""
    if "\x00" in value:
        msg = "SQL string value must not contain NUL bytes"
        raise ValueError(msg)
    return value.replace("'", "''")


def first_sql_statement(query: str, parse: Callable[[str], list[Statement]]) -> str:
    """Keep the first DuckDB statement and unwrap backticks only around the whole query."""
    import duckdb  # noqa: PLC0415 - keep DuckDB optional for non-SQL toolkits

    sql = query.strip()
    for wrapper in ("```", "`"):
        if sql.startswith(wrapper) and sql.endswith(wrapper):
            sql = sql.removeprefix(wrapper).removesuffix(wrapper).strip()
            break

    if sql.startswith(";"):
        return ""
    if ";" not in sql:
        return sql

    # Keep the separator so DuckDB can normalize Unicode spaces immediately before it.
    sql_bytes = sql.encode("utf-8")
    end = next(
        (
            offset + 1
            for offset, token in duckdb.tokenize(sql)
            if token == duckdb.token_type.operator and sql_bytes.startswith(b";", offset)
        ),
        len(sql_bytes),
    )
    try:
        statements = parse(sql_bytes[:end].decode("utf-8"))
    except duckdb.ParserException:
        # The parser may recognize quoted text that the tokenizer split at an internal semicolon.
        if end == len(sql_bytes):
            raise
        statements = parse(sql)
    return statements[0].query.strip() if statements else ""


def require_non_empty(value: str | None, field_name: str) -> str:
    """Return stripped ``value`` or raise ``ValueError`` naming ``field_name``."""
    if not isinstance(value, str) or not value.strip():
        msg = f"{field_name} is required."
        raise ValueError(msg)
    return value.strip()


def require_non_blank_text(value: str | None, label: str) -> str:
    """Return ``value`` verbatim after verifying it is a non-blank string."""
    if not isinstance(value, str) or not value.strip():
        msg = f"{label} is required."
        raise ValueError(msg)
    return value


def _param_names(fields: str | Collection[str]) -> Collection[str]:
    return fields.split() if isinstance(fields, str) else fields


def _unexpected_params(allowed: str | Collection[str], provided: Mapping[str, object]) -> list[str]:
    allowed_names = _param_names(allowed)
    return [name for name, value in provided.items() if value is not None and name not in allowed_names]


def unexpected_action_args_error(
    action: str,
    allowed: str | Collection[str],
    provided: Mapping[str, object],
    *,
    phrase: str = "not used",
    hints: Mapping[str, str] | None = None,
) -> str | None:
    """Return an error string when ``provided`` has non-``None`` keys outside ``allowed``."""
    unexpected = _unexpected_params(allowed, provided)
    if not unexpected:
        return None
    verb = "is" if len(unexpected) == 1 else "are"
    hint = next((hints[name] for name in unexpected if hints and name in hints), "")
    return f"{', '.join(unexpected)} {verb} {phrase} for action {action!r}." + (f" {hint}" if hint else "")


def validate_action_params(
    function_name: str | None,
    action: object,
    allowed_by_action: Mapping[str, str | Collection[str]],
    params: Mapping[str, object],
    *,
    required_by_action: Mapping[str, str | Collection[str]] | None = None,
    reject_blank_required: bool = False,
    sibling: tuple[str, Collection[str]] | None = None,
) -> str | None:
    """Validate ``action``, reject unexpected non-``None`` parameters, and check required parameters."""
    allowed = allowed_by_action.get(action) if isinstance(action, str) else None
    if allowed is None:
        label = f"{function_name} action" if function_name else "action"
        expected = ", ".join(allowed_by_action)
        hint = (
            f" Use {sibling[0]}(action={action!r}) instead."
            if sibling is not None and isinstance(action, str) and action in sibling[1]
            else ""
        )
        return f"Unsupported {label} {action!r}. Expected one of: {expected}.{hint}"
    assert isinstance(action, str)
    if unexpected := _unexpected_params(allowed, params):
        names = ", ".join(f"'{name}'" for name in unexpected)
        return f"Parameter(s) {names} cannot be used with action={action!r}."
    if required_by_action is not None:
        required = _param_names(required_by_action.get(action, ()))
        missing = [
            name
            for name in required
            if (value := params.get(name)) is None
            or (reject_blank_required and isinstance(value, str) and not value.strip())
        ]
        if missing:
            names = ", ".join(f"'{name}'" for name in missing)
            return f"Parameter(s) {names} required for action={action!r}."
    return None


def require_enabled_action(action: str, enabled: Iterable[str]) -> str | None:
    """Return an error string if ``action`` is disabled, otherwise ``None``."""
    allowed = tuple(enabled)
    if action not in allowed:
        return f"Action {action!r} is disabled. Enabled actions: {', '.join(allowed)}"
    return None


def reject_unexpected_args(
    action: str,
    allowed_fields: Mapping[str, str],
    provided: Mapping[str, bool],
) -> str | None:
    """Return an error string if any argument marked set in ``provided`` is not allowed for ``action``."""
    allowed = set(allowed_fields.get(action, "").split())
    unexpected = [name for name, is_set in provided.items() if is_set and name not in allowed]
    if not unexpected:
        return None
    names = ", ".join(f"`{name}`" for name in unexpected)
    return f"Parameter(s) {names} cannot be used with action={action!r}."


def safe_path_segment(value: object, field_name: str) -> str:
    """Validate and URL-encode a single REST path segment, rejecting traversal and delimiters."""
    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or value in {".", ".."}
        or len(value) > 1024
        or any(ch in "/\\?#%" or ord(ch) < 32 or ord(ch) == 127 for ch in value)
    ):
        msg = f"Invalid {field_name}: must be a single path segment without '/', '\\\\', '?', '#', '%', or '..'."
        raise ValueError(msg)
    return quote(value, safe="")


def safe_host_label(value: object, field_name: str) -> str:
    """Validate a single DNS subdomain label (e.g. shop or company subdomain)."""
    if not isinstance(value, str) or not _HOST_LABEL_RE.fullmatch(value.strip()):
        msg = f"Invalid {field_name}: must be a single DNS label of letters, digits, and hyphens."
        raise ValueError(msg)
    return value.strip().lower()


def json_dumps(payload: Any) -> str:  # noqa: ANN401
    """Serialize ``payload`` to compact JSON, stringifying non-JSON values safely."""
    return json.dumps(payload, default=str)


def error_json(message: str, **extra: Any) -> str:  # noqa: ANN401
    """Return a JSON error payload."""
    return json_dumps({"error": message, **extra})


class NativeStatusError(str):
    """Distinguish our own failure text from arbitrary command or file output with the same bytes."""

    __slots__ = ()


def status_error_json(message: str) -> str:
    """Return a JSON status/message error payload."""
    return NativeStatusError(json.dumps({"status": "error", "message": message}))


def format_http_error(
    service: str,
    exc: Exception,
    *,
    secrets: Iterable[str | None] = (),
    detail_path: tuple[str, ...] = ("message",),
) -> str:
    """Format an HTTP/JSON error with optional nested detail extraction and secret redaction."""
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        detail = ""
        try:
            body: Any = exc.response.json()
        except ValueError:
            body = None
        for key in detail_path:
            if not isinstance(body, dict):
                body = None
                break
            body = body.get(key)
        if isinstance(body, str):
            detail = body.strip()
            for secret in secrets:
                if secret:
                    detail = detail.replace(secret, "[REDACTED]")
        return f"{service} API error ({status}): {detail}" if detail else f"{service} API error ({status})"
    return f"{service} request failed: {type(exc).__name__}"


def prepare_python_code(code: str) -> str:
    """Normalize lowercase Python literal names without changing other source text."""
    with StringIO(code, newline="") as source:
        lines = source.readlines()
        source.seek(0)
        try:
            for token in tokenize.generate_tokens(source.readline):
                if token.type == tokenize.NAME and token.string in _PYTHON_LITERAL_NAMES:
                    row, col = token.start
                    line = lines[row - 1]
                    # Replacing one character leaves later token positions unchanged.
                    lines[row - 1] = line[:col] + line[col].upper() + line[col + 1 :]
        except (tokenize.TokenError, SyntaxError, UnicodeError):
            return code
    return "".join(lines)
