"""Transport-neutral tool discovery, schema, and validation helpers."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Optional

import pytest
from pydantic import ValidationError, validate_call
from structlog.testing import capture_logs

from mindroom.llm.provider import ToolSpec
from mindroom.tool_system.authoring import passthrough_tool
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.tool_access import (
    _PROPERTY_PREVIEW_LIMIT,
    _VALIDATION_MESSAGE_LIMIT,
    InvalidToolArgumentsError,
    search_tool_metadata,
    tool_definition,
    validate_tool_arguments,
)
from mindroom.tool_system.toolkits import adapt_callable, toolkit_function
from mindroom.tools.website import website_tools


def test_adapted_schema_is_a_copy_that_leaves_the_function_unchanged() -> None:
    """Adapting a function derives the schema the model sees while preserving the live function and its binding."""

    def list_files(path: str) -> str:
        return path

    parameters = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
    marked = passthrough_tool(name="list", parameters=parameters)(list_files)

    adapted = adapt_callable(marked)

    assert adapted.parameters == parameters
    assert adapted.parameters is not parameters
    assert adapted.entrypoint is list_files


def test_a_tool_definition_shows_the_model_its_name_description_and_schema_only() -> None:
    """Strict mode and the approval flags are each route's to send, and a missing description shows as empty."""
    parameters = {"type": "object", "properties": {"path": {"type": "string"}}}
    tool = ToolSpec(
        name="list",
        description=None,
        parameters=parameters,
        strict=True,
    )

    definition = tool_definition(tool)

    assert definition == {"name": "list", "description": "", "parameters": parameters}
    assert definition["parameters"] is not parameters


def test_website_return_hint_is_discovery_metadata_only() -> None:
    """An authored hint describes the existing JSON-text return, not the provider tool definition."""
    function = toolkit_function(website_tools()(), "website_read_url")
    assert function is not None
    assert function.returns == "JSON string: list of {name, meta_data: {url, chunk, chunk_size}, content}."
    assert "returns" not in tool_definition(function.definition())


def test_search_tool_metadata_recalls_either_word_and_ranks_relevance() -> None:
    """Shorter matching records win, and genuine ties keep their original positions."""
    items = [
        {"toolkit": "notes", "description": "File entries for private and shared workspaces"},
        {"toolkit": "drive", "description": "File entries"},
        {"toolkit": "disk", "description": "File entries"},
        {"toolkit": "schedule", "owner": "calendar"},
        {"toolkit": "ignore", "metadata": {"description": "file calendar"}},
    ]

    matches = search_tool_metadata(items, "files calendar", 5)
    assert matches == [items[3], items[1], items[2], items[0]]
    assert search_tool_metadata(items, "files calendar", 2) == matches[:2]
    assert search_tool_metadata(items, "", 2) == search_tool_metadata(items, " \t", 2) == items[:2]
    assert search_tool_metadata(items, "socks", 5) == []


def test_search_tool_metadata_does_not_index_follow_up_hints() -> None:
    """Generic MCP navigation text is returned but cannot make an unrelated toolkit match."""
    hint = "Search this agent and toolkit to see its functions."
    calculator = {"toolkit": "calculator", "description": "Do arithmetic", "next": hint}
    agenda = {"toolkit": "agenda", "description": "Browse calendar events", "next": hint}

    assert search_tool_metadata([calculator], "search calendar", 5) == []
    assert search_tool_metadata([calculator, agenda], "search calendar", 5) == [agenda]


def test_search_tool_metadata_ranks_gmail_first_for_search_mail() -> None:
    """A whole-word hit plus a partial hit beats built-ins matching only the first word."""
    metadata = builtin_tool_registry().entries
    toolkits = ("duckduckgo", "baidusearch", "giphy", "wikipedia", "filesystem", "gmail")
    items = [{"toolkit": name, "description": metadata[name].description} for name in toolkits]

    matches = search_tool_metadata(items, "search mail", 5)

    assert len(matches) == 5
    assert matches[0]["toolkit"] == "gmail"


_PARTIAL_NAME_CATALOG = [("email", ""), ("gmail", ""), ("calendar", "")]


@pytest.mark.parametrize(
    ("query", "catalog", "order"),
    [
        (
            "send email",
            [("outbox", "Send"), ("drafts", "Resend from emailboxes"), ("inbox", "Send an email")],
            [2, 0, 1],
        ),
        ("mail", _PARTIAL_NAME_CATALOG, [0, 1]),
        ("calend", _PARTIAL_NAME_CATALOG, [2]),
        ("mail", [("gmail", ""), ("inbox", "mail"), ("mail", "Manage private message relays and accounts")], [2, 1, 0]),
        ("mail address", [("email", ""), ("gmail", "Addressbook"), ("inbox", "Read mail")], [2, 1, 0]),
    ],
    ids=["two-tokens", "partial-tie", "partial-prefix", "exact-and-token-boosts", "substring-coverage"],
)
def test_search_tool_metadata_orders_token_and_substring_matches(
    query: str,
    catalog: list[tuple[str, str]],
    order: list[int],
) -> None:
    """Check exact, token, and substring ranking, including coverage and catalog-order ties."""
    items = [{"toolkit": name, "description": description} for name, description in catalog]

    assert search_tool_metadata(items, query, 5) == [items[index] for index in order]


@pytest.mark.parametrize(
    ("description", "query"),
    [("Погода на неделю", "погода"), ("查看日历事件", "日历"), ("读取PDF文件", "PDF"), ("搜索GitHub仓库", "GitHub")],
    ids=["cyrillic-word", "cjk-substring", "mixed-pdf", "mixed-github"],
)
def test_search_tool_metadata_matches_multilingual_descriptions(description: str, query: str) -> None:
    """Terms in multilingual prose work even without spaces between words or scripts."""
    matching = {"toolkit": "matching", "description": description}
    unrelated = {"toolkit": "calculator", "description": "Do arithmetic"}

    assert search_tool_metadata([unrelated, matching], query, 5) == [matching]


@pytest.mark.parametrize("query", [" ARCHIVE.MoveFile ", "movefile", "archive"])
def test_search_tool_metadata_boosts_exact_identities(query: str) -> None:
    """An exact toolkit, qualified function, or bare function beats matching prose."""
    items = [
        {"toolkit": "docs", "function": "guide", "description": "archive archive MoveFile MoveFile"},
        {"toolkit": "archive", "name": "MoveFile", "description": "Persist resource"},
    ]

    assert search_tool_metadata(items, query, 1) == [items[1]]


@pytest.mark.parametrize(
    ("schema", "arguments", "detail"),
    [
        ({"required": ["path"]}, {}, 'Missing required property "path" at $'),
        (
            {
                "properties": {"destination": {}},
                "patternProperties": {"^x-": {}},
                "additionalProperties": False,
            },
            {"x-label": "allowed", "destinaton": "not reported"},
            'Unexpected property "destinaton" at $; did you mean "destination"?',
        ),
        (
            {"properties": {"rows": {"items": {"properties": {"count": {"type": ["integer", "null"]}}}}}},
            {"rows": [{"count": "wrong"}]},
            "$.rows[0].count: expected integer or null",
        ),
        (
            {"properties": {"mode": {"enum": ["fast", "safe"]}}},
            {"mode": "sk-test-do-not-echo"},
            '$.mode: expected one of "fast", "safe"',
        ),
        (
            {"properties": {"mode": {"enum": ('quote"\n', 2, 1.5, True, False, None)}}},
            {"mode": "wrong"},
            r'$.mode: expected one of "quote\"\n", 2, 1.5, true, false, null',
        ),
    ],
    ids=["required", "typo", "nested-type", "enum-strings", "enum-mixed-scalars"],
)
def test_validate_tool_arguments_reports_safe_field_details(schema: dict, arguments: dict, detail: str) -> None:
    """Only safe, structured information (not raw validator output) reaches the caller."""
    with pytest.raises(InvalidToolArgumentsError) as exc:
        validate_tool_arguments(schema, arguments)
    assert str(exc.value) == f"Invalid tool arguments: {detail}"


def test_validate_tool_arguments_bounds_enum_hints_at_value_boundaries() -> None:
    """Every reported choice is a complete JSON value, and the omission marker fits too."""
    values = [f"option_{index:02}" for index in range(50)]
    schema = {"properties": {"mode": {"enum": values}}}

    with pytest.raises(InvalidToolArgumentsError) as exc:
        validate_tool_arguments(schema, {"mode": "wrong"})

    message = str(exc.value)
    prefix = "Invalid tool arguments: $.mode: expected one of "
    assert message.startswith(prefix)
    assert message.endswith(", ...")
    assert len(message) <= _VALIDATION_MESSAGE_LIMIT
    shown = json.loads(f"[{message.removeprefix(prefix).removesuffix(', ...')}]")
    assert shown == values[: len(shown)]
    assert 0 < len(shown) < len(values)
    assert len(message) + len(f", {json.dumps(values[len(shown)])}") > _VALIDATION_MESSAGE_LIMIT


def test_validate_tool_arguments_shows_all_enum_values_at_exact_limit() -> None:
    """Do not reserve space for an omission marker when every encoded choice fits."""
    value = "é" * 33 + "12345"
    schema = {"properties": {"mode": {"enum": [value, 0]}}}

    with pytest.raises(InvalidToolArgumentsError) as exc:
        validate_tool_arguments(schema, {"mode": "wrong"})

    message = str(exc.value)
    assert message == f"Invalid tool arguments: $.mode: expected one of {json.dumps(value)}, 0"
    assert len(message) == _VALIDATION_MESSAGE_LIMIT


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([*(f"option_{index}" for index in range(50)), {}], id="object-after-fitting-prefix"),
        pytest.param(["fast", ["safe"]], id="array"),
        pytest.param(["fast", "x" * (_PROPERTY_PREVIEW_LIMIT + 1)], id="overlong-string"),
        pytest.param([], id="empty"),
        pytest.param("fast", id="not-a-sequence-of-choices"),
        pytest.param([float("nan")], id="nan"),
        pytest.param([float("inf")], id="infinite"),
        pytest.param(["é" * _PROPERTY_PREVIEW_LIMIT, "fast"], id="first-encoded-value-exceeds-budget"),
    ],
)
def test_validate_tool_arguments_omits_unusable_enum_hints(values: object) -> None:
    """Do not preview malformed enums, unsafe choices, or a first token that cannot fit."""
    schema = {"properties": {"mode": {"enum": values}}}

    with pytest.raises(InvalidToolArgumentsError) as exc:
        validate_tool_arguments(schema, {"mode": "wrong"})

    assert str(exc.value) == "Invalid tool arguments: $.mode: expected an allowed enum value"


@pytest.mark.parametrize(
    ("parameters", "detail"),
    [
        ({"properties": {"room_id": {}}}, 'Unexpected property "roomd" at $; did you mean "room_id"?'),
        ({"properties": {"roomd": {}}}, None),
        ({"properties": {}}, 'Unexpected property "roomd" at $'),
        ({}, 'Unexpected property "roomd" at $'),
    ],
)
def test_unexpected_keyword_error_uses_only_offered_properties(parameters: dict, detail: str | None) -> None:
    """Do not report unoffered names as hints, and never include the input value."""

    @validate_call
    def lookup(room_id: str = "") -> str:
        return room_id

    arguments = {"roomd": "private-value"}
    with pytest.raises(ValidationError) as exc:
        lookup(**arguments)

    error = InvalidToolArgumentsError.from_unexpected_keyword(parameters, arguments, exc.value)
    assert (str(error) if error is not None else None) == (f"Invalid tool arguments: {detail}" if detail else None)
    assert InvalidToolArgumentsError.from_unexpected_keyword(parameters, {}, exc.value) is None


def test_unexpected_keyword_error_ignores_other_failures() -> None:
    """A normal type error, even on an originally supplied key, is not a keyword rejection."""

    @validate_call
    def lookup(count: int) -> int:
        return count

    with pytest.raises(ValidationError) as exc:
        lookup(count="wrong")
    assert InvalidToolArgumentsError.from_unexpected_keyword({}, {"count": "wrong"}, exc.value) is None
    assert InvalidToolArgumentsError.from_unexpected_keyword({}, {}, RuntimeError("internal")) is None


def test_timeout_hints_at_kill_after_only_when_offered() -> None:
    """The shell timeout rename is a hint, not an accepted alias or a global rule."""
    schema = {"type": "object", "properties": {"kill_after": {"type": "integer"}}, "additionalProperties": False}
    arguments = {"timeout": 10}
    with pytest.raises(InvalidToolArgumentsError) as exc:
        validate_tool_arguments(schema, arguments)
    assert str(exc.value) == 'Invalid tool arguments: Unexpected property "timeout" at $; use "kill_after" instead'
    schema["properties"]["timeout"] = {"type": "integer"}
    validate_tool_arguments(schema, arguments)


def test_validate_tool_arguments_does_not_echo_large_values_or_keys() -> None:
    """Property names may be truncated, but submitted values must never appear in diagnostics."""
    secret = "private-value" * 10_000
    key = "misspelled\n" * 10_000

    with pytest.raises(ValueError, match=r'^Invalid tool arguments: Unexpected property "misspelled') as exc:
        validate_tool_arguments({"additionalProperties": False}, {key: secret})
    message = str(exc.value)
    assert len(message) <= 256
    assert "\n" not in message
    assert "private-value" not in message

    with pytest.raises(ValueError, match=r"^Invalid tool arguments: \$\.notes: expected integer$"):
        validate_tool_arguments({"properties": {"notes": {"type": "integer"}}}, {"notes": secret})


def test_validate_tool_arguments_rejects_malformed_and_remote_schemas() -> None:
    """Malformed arguments and network-resolved schemas fail before any tool body can run."""
    schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": False,
    }

    validate_tool_arguments(schema, {"path": "/documents"})
    with pytest.raises(ValueError, match="Invalid tool arguments"):
        validate_tool_arguments(schema, {"path": 42})
    ref = "https://schema.example.org/private-schema.json"
    with capture_logs() as logs, pytest.raises(InvalidToolArgumentsError, match=r"^Invalid tool arguments$") as exc:
        validate_tool_arguments({"$ref": ref}, {"private-key": "private-value"})

    cause = exc.value.__cause__
    assert cause is not None
    assert ref in str(cause)
    event = "tool_argument_schema_error"
    assert [log for log in logs if log["event"] == event] == [
        {"event": event, "log_level": "warning", "error_type": type(cause).__name__},
    ]


def test_validate_tool_arguments_allows_explicit_null_only_for_derived_nullable_optional_parameters() -> None:
    """Explicit JSON ``null`` is admitted for derived ``X | None = None`` params, not non-nullable or authored ones."""

    def lookup(
        query: str,
        tag: str | None = None,
        legacy: Optional[int] = None,  # noqa: UP045
        count: int = 5,
    ) -> str:
        return f"{query}:{tag}:{legacy}:{count}"

    derived = adapt_callable(lookup)
    assert derived.parameters["properties"]["tag"] == {"type": "string"}
    assert derived.parameters["properties"]["legacy"] == {"type": "integer"}
    assert derived.parameters["properties"]["count"] == {"type": "integer"}
    assert derived.nullable_optional_parameters == frozenset({"tag", "legacy"})

    # Derived nullable optional parameters still admit explicit null via ToolFunction validation.
    validate_tool_arguments(derived, {"query": "hi", "tag": None, "legacy": None})
    validate_tool_arguments(derived, {"query": "hi"})
    with pytest.raises(ValueError, match="Invalid tool arguments"):
        validate_tool_arguments(derived, {"query": "hi", "tag": 123})
    # Non-nullable optional parameters with a concrete default still reject explicit null.
    with pytest.raises(ValueError, match="Invalid tool arguments"):
        validate_tool_arguments(derived, {"query": "hi", "count": None})
    # A property promoted to required or hidden by offered_function still rejects explicit null.
    required_tag = replace(derived, parameters={**derived.parameters, "required": ["query", "tag"]})
    with pytest.raises(ValueError, match="Invalid tool arguments"):
        validate_tool_arguments(required_tag, {"query": "hi", "tag": None})
    hidden_tag = replace(
        derived,
        parameters={
            **derived.parameters,
            "properties": {"query": {"type": "string"}},
            "additionalProperties": False,
        },
    )
    with pytest.raises(ValueError, match="Invalid tool arguments"):
        validate_tool_arguments(hidden_tag, {"query": "hi", "tag": None})

    # Authored schemas and raw dicts without null still reject explicit null.
    authored_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "tag": {"type": "string"}},
        "required": ["query"],
    }

    @passthrough_tool(name="authored_lookup", parameters=authored_schema)
    def authored_lookup(query: str, tag: str | None = None) -> str:
        return f"{query}:{tag}"

    authored = adapt_callable(authored_lookup)
    assert authored.nullable_optional_parameters == frozenset()
    with pytest.raises(ValueError, match="Invalid tool arguments"):
        validate_tool_arguments(authored, {"query": "hi", "tag": None})
    with pytest.raises(ValueError, match="Invalid tool arguments"):
        validate_tool_arguments(authored_schema, {"query": "hi", "tag": None})
