"""Transport-neutral tool discovery, schema, and validation helpers."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator  # noqa: TC003 - Validation resolves the tool's return annotation.
from dataclasses import replace
from functools import wraps
from typing import TYPE_CHECKING, Annotated, Any, Optional

import pytest
from pydantic import AliasChoices, ConfigDict, Field, validate_call

from mindroom.custom_tools.calculator import CalculatorTools
from mindroom.custom_tools.filesystem import FilesystemTools
from mindroom.custom_tools.matrix_room import MatrixRoomTools
from mindroom.custom_tools.sleep import SleepTools
from mindroom.llm.provider import ToolSpec
from mindroom.tool_jobs.background_after import BACKGROUND_AFTER
from mindroom.tool_jobs.execution import project_definitions
from mindroom.tool_system.authoring import Toolkit, passthrough_tool, tool
from mindroom.tool_system.invocation import DETACHED_SESSION_ID, ToolCallContext, run_tool_call
from mindroom.tool_system.output_files import ToolOutputFilePolicy
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.tool_access import (
    InvalidToolArgumentsError,
    search_tool_metadata,
    tool_definition,
    validate_tool_arguments,
)
from mindroom.tool_system.tool_schema import entrypoint_keywords
from mindroom.tool_system.toolkits import adapt_callable, configure_toolkit_functions, toolkit_function
from mindroom.tools.website import website_tools

if TYPE_CHECKING:
    from pathlib import Path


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
            {"properties": {"mode": {"enum": ["summary", "full"]}}},
            {"mode": "wrong"},
            "$.mode: expected an allowed enum value",
        ),
    ],
    ids=["required", "typo", "nested-type", "enum"],
)
def test_validate_tool_arguments_reports_safe_field_details(schema: dict, arguments: dict, detail: str) -> None:
    """Only safe, structured information (not raw validator output) reaches the caller."""
    with pytest.raises(InvalidToolArgumentsError) as exc:
        validate_tool_arguments(schema, arguments)
    assert str(exc.value) == f"Invalid tool arguments: {detail}"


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


def test_validate_tool_arguments_suggests_keyword_for_an_open_builtin_schema() -> None:
    """A typo gets a hint without changing the built-in's published schema or tightening raw schema validation."""
    function = toolkit_function(MatrixRoomTools(), "matrix_room")
    assert function is not None
    arguments = {"action": "agents", "limt": 5}

    validate_tool_arguments(function.parameters, arguments)
    with pytest.raises(InvalidToolArgumentsError) as exc:
        validate_tool_arguments(function, arguments)
    assert str(exc.value) == 'Invalid tool arguments: Unexpected property "limt" at $; did you mean "limit"?'
    assert "additionalProperties" not in function.definition().parameters
    validate_tool_arguments(function, {"action": "agents", "limit": 5})


def test_validate_tool_arguments_only_exempts_wait_budget_from_implicit_validation() -> None:
    """A runtime keyword leaves explicit schema rules and the set of offered suggestion candidates intact."""
    function = toolkit_function(SleepTools(), "sleep")
    assert function is not None
    assert BACKGROUND_AFTER not in function.parameters["properties"]
    runtime_keywords = {BACKGROUND_AFTER}
    arguments = {"seconds": 0, BACKGROUND_AFTER: None}
    validate_tool_arguments(function, arguments, runtime_keywords=runtime_keywords)

    closed = replace(function, parameters={**function.parameters, "additionalProperties": False})
    with pytest.raises(InvalidToolArgumentsError, match='Unexpected property "background_after"'):
        validate_tool_arguments(closed, arguments, runtime_keywords=runtime_keywords)

    (offered,) = project_definitions((function.definition(),), {function.name: None})
    with pytest.raises(
        InvalidToolArgumentsError,
        match=r'Unexpected property "background_aftr".*did you mean "background_after"',
    ):
        validate_tool_arguments(
            replace(function, parameters=offered.parameters),
            {"seconds": 0, "background_aftr": None},
            runtime_keywords=runtime_keywords,
        )


def test_validate_tool_arguments_allows_hidden_calculator_output_path(tmp_path: Path) -> None:
    """The gateway admits the real wrapper's hidden keyword, but hints only at offered calculator inputs."""
    calculator = configure_toolkit_functions(CalculatorTools(), output_files=ToolOutputFilePolicy(tmp_path))
    function = toolkit_function(calculator, "calculate")
    assert function is not None
    assert "mindroom_output_path" not in function.parameters["properties"]
    arguments = {"action": "add", "a": 1, "b": 2}
    redirect = {"mindroom_output_path": "sum.json"}

    validate_tool_arguments(function, {**arguments, **redirect})
    receipt = function.entrypoint(**arguments, **redirect)
    assert receipt["mindroom_tool_output"]["status"] == "saved_to_file"
    assert json.loads((tmp_path / "sum.json").read_text())["result"] == 3

    with pytest.raises(InvalidToolArgumentsError) as exc:
        validate_tool_arguments(function, {"acton": "add", "a": 1, "b": 2, **redirect})
    assert str(exc.value) == 'Invalid tool arguments: Unexpected property "acton" at $; did you mean "action"?'

    for valid_redirect in ({}, redirect):
        with pytest.raises(InvalidToolArgumentsError) as exc:
            validate_tool_arguments(function, {**arguments, **valid_redirect, "mindroom_output_pat": "unused"})
        assert str(exc.value) == 'Invalid tool arguments: Unexpected property "mindroom_output_pat" at $'


def test_validate_tool_arguments_keeps_filesystem_wrapper_closed(tmp_path: Path) -> None:
    """The actual shared-directory wrapper preserves closed keyword validation and typo hints."""
    toolkit = configure_toolkit_functions(
        FilesystemTools(base_dir=tmp_path),
        output_files=ToolOutputFilePolicy(tmp_path),
    )
    function = toolkit_function(toolkit, "read_file")
    assert function is not None
    assert "additionalProperties" not in function.parameters
    with pytest.raises(
        InvalidToolArgumentsError,
        match=r'Unexpected property "limt".*did you mean "limit"',
    ):
        validate_tool_arguments(function, {"path": "notes.txt", "limt": 5})


@pytest.mark.asyncio
async def test_validate_tool_arguments_leaves_wrapped_plugin_keywords_opaque(tmp_path: Path) -> None:
    """A plugin may translate a legacy key; wraps copies the inner stream wrapper's metadata, not its behavior."""

    async def lookup(query: str = "") -> AsyncIterator[str]:
        yield query

    stream = adapt_callable(lookup)
    assert entrypoint_keywords(stream.entrypoint) == {"query"}

    @passthrough_tool(parameters=dict(stream.parameters))
    @wraps(stream.entrypoint)
    async def legacy(*args: object, **kwargs: object) -> str:
        if "q" in kwargs:
            kwargs["query"] = kwargs.pop("q")
        return "".join([chunk async for chunk in stream.entrypoint(*args, **kwargs)])

    toolkit = configure_toolkit_functions(Toolkit(tools=[legacy]), output_files=ToolOutputFilePolicy(tmp_path))
    function = toolkit_function(toolkit, "lookup")
    assert function is not None
    assert entrypoint_keywords(function.entrypoint) is None
    arguments = {"q": "room"}
    validate_tool_arguments(function, arguments)
    context = ToolCallContext(run_id="gateway", session_id=DETACHED_SESSION_ID, user_id=None)
    result = await run_tool_call(function, arguments, context, middleware=())
    assert result.succeeded
    assert result.value == "room"


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "expected"), [("choose", "room!"), ("validate_alias", "room"), ("alias", "room")])
async def test_validate_tool_arguments_accepts_pydantic_validation_aliases(name: str, expected: str) -> None:
    """Gateway admission preserves hidden Pydantic aliases, including on streaming @tool methods."""
    alias_field = Field(alias="q")

    class SearchTools(Toolkit):
        @tool
        async def choose(
            self,
            query: Annotated[str, Field(validation_alias=AliasChoices("query", "q"))] = "",
        ) -> AsyncIterator[str]:
            yield query
            yield "!"

        @tool
        async def validate_alias(self, query: Annotated[str, Field(validation_alias="q")] = "") -> str:
            return query

        @tool
        def alias(self, query: str = alias_field) -> str:
            return query

    function = toolkit_function(SearchTools(), name)
    assert function is not None
    assert set(function.parameters["properties"]) == {"query"}
    arguments = {"q": "room"}
    validate_tool_arguments(function, arguments)
    context = ToolCallContext(run_id="gateway", session_id=DETACHED_SESSION_ID, user_id=None)
    result = await run_tool_call(function, arguments, context, middleware=())
    assert result.succeeded
    assert result.value == expected

    with pytest.raises(InvalidToolArgumentsError) as exc:
        validate_tool_arguments(function, {**arguments, "quey": "typo"})
    assert str(exc.value) == 'Invalid tool arguments: Unexpected property "quey" at $; did you mean "query"?'


def test_validate_tool_arguments_leaves_opaque_pydantic_rules_to_runtime() -> None:
    """An external validate_call can supply aliases and extra-key rules the gateway cannot inspect."""

    @passthrough_tool(parameters={"type": "object", "properties": {"query": {"type": "string"}}})
    @validate_call(config=ConfigDict(alias_generator=str.upper, extra="allow"))
    def lookup(query: str = "") -> str:
        return query

    function = adapt_callable(lookup)
    arguments = {"QUERY": "room"}
    validate_tool_arguments(function, arguments)
    assert function.entrypoint(**arguments) == "room"


def test_validate_tool_arguments_allows_kwargs_and_named_compat_parameters() -> None:
    """Extra keys remain valid when the entrypoint actually accepts them."""

    def flexible(query: str, **options: object) -> object:
        return options.get(query)

    def lookup(query: str, *, legacy_tag: str = "") -> str:
        return query + legacy_tag

    validate_tool_arguments(adapt_callable(flexible), {"query": "hi", "extra": "value"})
    function = adapt_callable(lookup)
    validate_tool_arguments(
        replace(
            function,
            parameters={**function.parameters, "properties": {"query": {"type": "string"}}},
            compat_parameters=frozenset({"legacy_tag"}),
        ),
        {"query": "hi", "legacy_tag": "value"},
    )


@pytest.mark.parametrize(
    "extra_schema",
    [
        {"additionalProperties": True},
        {"additionalProperties": {"type": "integer"}},
        {"patternProperties": {"^extra$": {"type": "integer"}}},
        {"unevaluatedProperties": {"type": "integer"}},
        *({key: [{"properties": {"extra": {"type": "integer"}}}]} for key in ("allOf", "anyOf", "oneOf")),
        {"$ref": "#/$defs/options", "$defs": {"options": {"properties": {"extra": {"type": "integer"}}}}},
    ],
)
def test_validate_tool_arguments_preserves_explicit_schema_rules(extra_schema: dict[str, Any]) -> None:
    """Authored root rules take precedence over inferred keyword validation."""

    @passthrough_tool(parameters={"type": "object", "properties": {"query": {"type": "string"}}, **extra_schema})
    def lookup(query: str) -> str:
        return query

    validate_tool_arguments(adapt_callable(lookup), {"query": "hi", "extra": 5})
