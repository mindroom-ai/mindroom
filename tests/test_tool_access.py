"""Transport-neutral tool discovery, schema, and validation helpers."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Optional

import pytest

from mindroom.llm.provider import ToolSpec
from mindroom.tool_system.authoring import passthrough_tool
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.tool_access import (
    search_tool_metadata,
    tool_definition,
    validate_tool_arguments,
)
from mindroom.tool_system.toolkits import adapt_callable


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


def test_search_tool_metadata_ranks_two_token_matches_above_single_word_and_substrings() -> None:
    """Covering both words with tokens beats a single token or two substring-only hits."""
    single_word = {"toolkit": "outbox", "description": "Send"}
    substrings = {"toolkit": "drafts", "description": "Resend from emailboxes"}
    both_words = {"toolkit": "inbox", "description": "Send an email"}

    assert search_tool_metadata([single_word, substrings, both_words], "send email", 5) == [
        both_words,
        single_word,
        substrings,
    ]


def test_search_tool_metadata_recalls_partial_toolkit_names() -> None:
    """Equal substring-only matches keep catalog order."""
    items = [{"toolkit": "email"}, {"toolkit": "gmail"}, {"toolkit": "calendar"}]

    assert search_tool_metadata(items, "mail", 5) == items[:2]
    assert search_tool_metadata(items, "calend", 5) == items[2:]


def test_search_tool_metadata_ranks_substrings_below_exact_and_token_matches() -> None:
    """Partial names cannot outrank a whole token or exact identity."""
    substring = {"toolkit": "gmail"}
    token = {"toolkit": "inbox", "description": "mail"}
    exact = {"toolkit": "mail", "description": "Manage private message relays and accounts"}

    assert search_tool_metadata([substring, token, exact], "mail", 5) == [exact, token, substring]


def test_search_tool_metadata_ranks_substrings_by_coverage_after_token_matches() -> None:
    """A token match wins even over two substrings, but either partial term can find a tool."""
    one_substring = {"toolkit": "email"}
    two_substrings = {"toolkit": "gmail", "description": "Addressbook"}
    token = {"toolkit": "inbox", "description": "Read mail"}

    assert search_tool_metadata([one_substring, two_substrings, token], "mail address", 5) == [
        token,
        two_substrings,
        one_substring,
    ]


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
            {"properties": {"mode": {"enum": ["summary", "full"]}}},
            {"mode": "wrong"},
            "$.mode: expected an allowed enum value",
        ),
    ],
    ids=["required", "typo", "nested-type", "enum"],
)
def test_validate_tool_arguments_reports_safe_field_details(schema: dict, arguments: dict, detail: str) -> None:
    """Only safe, structured information (not raw validator output) reaches the caller."""
    with pytest.raises(ValueError, match=f"^{re.escape(f'Invalid tool arguments: {detail}')}$"):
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
    with pytest.raises(ValueError, match=r"^Invalid tool arguments$"):
        validate_tool_arguments({"$ref": "https://schema.example.org/remote.json"}, {})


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
