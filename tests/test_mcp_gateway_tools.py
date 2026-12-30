"""Bounded personal tool discovery and execution through canonical toolkits."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
from collections.abc import AsyncIterator, Iterator  # noqa: TC003 - Agno reads tool annotations at runtime.
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, cast

import pytest
from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations

from mindroom import constants
from mindroom.api.config_lifecycle import ApiSnapshot
from mindroom.api.connection_agents import resolve_connection_agent, resolve_connection_user
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.main import Config
from mindroom.config.models import EffectiveToolConfig, ToolConfigEntry, lazy_loading_prohibited_reason
from mindroom.config.plugin import PluginEntryConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.credentials.manager import get_runtime_credentials_manager, save_scoped_credentials
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.mcp.config import MCPServerConfig
from mindroom.mcp.manager import MCPServerManager
from mindroom.mcp.oauth import mcp_oauth_provider
from mindroom.mcp_gateway import toolkits as gateway_toolkits
from mindroom.mcp_gateway import tools as gateway
from mindroom.mcp_gateway.oauth import GatewayOAuthProvider
from mindroom.mcp_gateway.selection import GatewaySelections
from mindroom.mcp_gateway.types import GatewayErrorCode, GatewayOwner
from mindroom.oauth.providers import OAuthConnectionRequired
from mindroom.tool_system import plugins as plugins_module
from mindroom.tool_system import toolkit_builder
from mindroom.tool_system import toolkits as toolkits_module
from mindroom.tool_system.authoring import Toolkit, passthrough_tool
from mindroom.tool_system.context_scope import current_call, get_tool_runtime_context
from mindroom.tool_system.declarations import ConfigField
from mindroom.tool_system.invocation import DETACHED_SESSION_ID
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import current_execution_identity, tool_runtime_context
from mindroom.tool_system.tool_function import ToolFunction, ToolGate
from mindroom.tool_system.tool_schema import tool_parameters
from mindroom.tool_system.toolkit_connections import RetainedToolkitCleanups
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.auxiliary_shell_helpers import scratch_runtime_paths
from tests.oauth_test_utils import publish_oauth_credentials
from tests.support.plugins import (
    GENERATION_PROBE_TOOL,
    publish_test_plugins,
    register_test_tool,
    write_generation_probe_plugin,
)
from tests.test_mcp_manager import _FakeClientSession, _patch_manager, _tool
from tests.test_script_tool_broker import _routed_connection_calculator
from tests.test_tool_hooks import _tool_runtime_context
from tests.tool_approval_helpers import judge_test_tool_function_as_shell

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.api.connection_agents import AgentToolContext
    from mindroom.hooks.context import ToolAfterCallContext, ToolBeforeCallContext, ToolEnvironmentContext
    from mindroom.mcp_gateway.types import InvocationResult
    from mindroom.tool_system.agent_tools import AgentTools


@pytest.fixture
def context(tmp_path: Path) -> AgentToolContext:
    """Use the same personal scope resolver as the HTTP boundary."""
    paths = constants.resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={
            "MINDROOM_CONNECTIONS_AGENT": "personal",
            "MATRIX_HOMESERVER": "https://example.org",
            "MINDROOM_PUBLIC_URL": "https://assistant.example.org",
        },
    )
    config = Config.model_validate(
        {
            "defaults": {"tools": []},
            "models": {"default": {"provider": "ollama", "id": "test-model"}},
            "agents": {
                "personal": {
                    "display_name": "Personal assistant",
                    "role": "Personal assistant",
                    "tools": ["calculator", {"name": "duckduckgo", "defer": True}],
                    "private": {"per": "user_agent"},
                    "access": {"users": ["@alice:example.org", "@bob:example.org"]},
                },
            },
        },
    )
    user = resolve_connection_user(
        ApiSnapshot(generation=1, runtime_paths=paths, runtime_config=config),
        "@alice:example.org",
    )
    return resolve_connection_agent(user, "personal")


@pytest.mark.asyncio
async def test_gateway_does_not_offer_auxiliary_named_shell(context: AgentToolContext, tmp_path: Path) -> None:
    """MCP has a requester identity but no live run that can own or authorize auxiliary workers."""
    config = context.config.model_copy(deep=True)
    config.defaults.allow_shell_without_worker = True
    config.agents["personal"].tools = ["shell"]
    config.agents["personal"].worker_tools = []
    config.agents["personal"].named_workers = 2
    context = replace(context, config=config, runtime_paths=scratch_runtime_paths(tmp_path))
    assert context.execution_identity.channel == "mcp"
    with idle_worker_cleanup_owner(auxiliary_scratch=True):
        catalog = await gateway.search_tools(context, toolkit="shell")
        schema = await gateway.get_tool(context, toolkit="shell", function="run_worker_command")
        called = await gateway.invoke_tool(
            context,
            toolkit="shell",
            function="run_worker_command",
            arguments={"worker": "box", "args": "true"},
        )
    assert "results" in catalog, catalog
    assert [item["function"] for item in catalog["results"]] == ["run_shell_command"]
    for response in (schema, called):
        assert "error" in response, response
        assert response["error"]["code"] == "tool_not_found"


@pytest.mark.asyncio
async def test_metadata_search_never_constructs_toolkit(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metadata search never constructs toolkit."""

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Metadata search constructed a toolkit")

    monkeypatch.setattr("mindroom.tool_system.toolkit_builder.build_agent_toolkit", forbidden)
    result = await gateway.search_tools(context)
    assert "error" not in result
    assert {item["toolkit"] for item in result["results"]} == {"calculator", "duckduckgo"}
    assert "inputSchema" not in json.dumps(result)
    limited = await gateway.search_tools(context, limit=1)
    assert "error" not in limited
    assert len(limited["results"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("toolkits_by_agent", "expected_agent"),
    [(None, "later"), ({"personal": ("calculator",), "later": ()}, "personal")],
    ids=["all-selected", "restricted"],
)
async def test_agent_search_ranks_selected_agents_before_applying_limit(
    context: AgentToolContext,
    toolkits_by_agent: dict[str, tuple[str, ...] | None] | None,
    expected_agent: str,
) -> None:
    """An earlier partial match cannot crowd out a better match on a later agent."""
    config = context.config.model_copy(deep=True)
    config.agents["later"] = config.agents["personal"].model_copy(
        update={"private": None, "credential_managers": [context.requester_id]},
    )
    user = resolve_connection_user(
        ApiSnapshot(
            generation=1,
            runtime_paths=context.runtime_paths,
            runtime_config=config,
        ),
        context.requester_id,
    )
    contexts = [resolve_connection_agent(user, name) for name in user.agent_names]
    initial = await gateway.search_agents(contexts, limit=1)
    assert "error" not in initial
    assert [item["agent"] for item in initial["results"]] == ["personal"]
    ranked = await gateway.search_agents(
        contexts,
        query="later calculator",
        limit=1,
        toolkits_by_agent=toolkits_by_agent,
    )
    assert "error" not in ranked
    assert [(item["agent"], item["toolkit"]) for item in ranked["results"]] == [(expected_agent, "calculator")]


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize(
    ("toolkit", "function"),
    [
        ("approved_egress", "request_network_access"),
        ("attachments", "attachment"),
        ("callback_manager", "mint_callback"),
        ("claude_agent", "claude_agent_write"),
        ("dynamic_workflow", "workflow_write"),
        ("workflow", "workflow_read"),
        ("workflow", "workflow_write"),
        ("external_trigger_manager", "triggers_write"),
        ("matrix_api", "matrix_api_read"),
        ("matrix_api", "matrix_api_write"),
        ("matrix_message", "matrix_message"),
        ("matrix_room", "matrix_room"),
        ("report_publishing", "publish_report"),
        ("scheduler", "scheduler"),
        ("thread_model", "thread_model"),
        ("thread_summary", "set_thread_summary"),
        ("triggers", "triggers_read"),
        ("triggers", "triggers_write"),
        ("usage_stats", "usage_stats"),
    ],
)
async def test_room_and_conversation_tools_are_hidden_and_cannot_be_selected(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
    toolkit: str,
    function: str,
    deferred: bool,
) -> None:
    """Tools that need a Matrix room or an agent conversation cannot be discovered or reached through the gateway."""
    config = context.config.model_copy(deep=True)
    # A control-plane tool cannot be deferred, so it is authored plain in both variants.
    # Request the retired name against an agent that explicitly has the real toolkit.
    authored_toolkit = "workflow" if toolkit == "dynamic_workflow" else toolkit
    can_defer = lazy_loading_prohibited_reason(authored_toolkit) is None
    entry = (
        ToolConfigEntry(name=authored_toolkit, defer=True)
        if deferred and can_defer
        else ToolConfigEntry(name=authored_toolkit)
    )
    config.agents["personal"].tools = ["calculator", entry]
    context = replace(context, config=config)

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Gateway constructed a toolkit that MCP calls cannot use")

    monkeypatch.setattr(toolkit_builder, "build_agent_toolkit", forbidden)
    result = await gateway.search_tools(context)
    assert "error" not in result
    assert [item["toolkit"] for item in result["results"]] == ["calculator"]
    for response in (
        await gateway.search_tools(context, toolkit=toolkit),
        await gateway.get_tool(context, toolkit=toolkit, function=function),
        await gateway.invoke_tool(context, toolkit=toolkit, function=function, arguments={}),
    ):
        assert response == {
            "error": {"code": "tool_not_found", "message": "This tool is not assigned to the selected agent."},
        }


def _egress_context(tmp_path: Path, *, broker_on: bool) -> AgentToolContext:
    """Resolve a personal agent configured with the Agent Keys toolkit."""
    paths = constants.resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={
            "MINDROOM_CONNECTIONS_AGENT": "personal",
            "MATRIX_HOMESERVER": "https://example.org",
            "MINDROOM_EGRESS_BROKER_PORT": "8768" if broker_on else "off",
        },
    )
    config = validate_config_with_runtime(
        {
            "defaults": {"tools": []},
            "models": {"default": {"provider": "ollama", "id": "test-model"}},
            "agents": {
                "personal": {
                    "display_name": "Personal assistant",
                    "tools": ["calculator", "egress_credentials"],
                    "private": {"per": "user_agent"},
                    "access": {"users": ["@alice:example.org"]},
                },
            },
        },
        paths,
    )
    snapshot = ApiSnapshot(generation=1, runtime_paths=paths, runtime_config=config)
    return resolve_connection_agent(resolve_connection_user(snapshot, "@alice:example.org"), "personal")


@pytest.mark.asyncio
@pytest.mark.parametrize("broker_on", [False, True])
async def test_egress_credentials_is_offered_only_while_the_broker_is_on(tmp_path: Path, *, broker_on: bool) -> None:
    """With the broker off an agent that lists the egress credentials tool does not offer it through the gateway."""
    context = _egress_context(tmp_path, broker_on=broker_on)

    searched = await gateway.search_tools(context)
    schema = await gateway.get_tool(context, toolkit="egress_credentials", function="list_egress_credentials")

    assert "error" not in searched
    assert [item["toolkit"] for item in searched["results"]] == (
        ["calculator", "egress_credentials"] if broker_on else ["calculator"]
    )
    if broker_on:
        assert "error" not in schema
        assert schema["function"] == "list_egress_credentials"
    else:
        assert schema == {
            "error": {"code": "tool_not_found", "message": "This tool is not assigned to the selected agent."},
        }


@pytest.mark.asyncio
async def test_egress_service_edit_requires_approval_on_the_gateway(tmp_path: Path) -> None:
    """The gateway lists credentials but cannot run an edit that needs a managed conversation job."""
    context = _egress_context(tmp_path, broker_on=True)
    toolkit, function = "egress_credentials", "edit_egress_service"

    catalog = await gateway.search_tools(context, toolkit=toolkit)
    assert "error" not in catalog
    names = {item["function"] for item in catalog["results"]}
    assert "list_egress_credentials" in names
    assert function not in names

    schema = await gateway.get_tool(context, toolkit=toolkit, function=function)
    assert "error" in schema
    assert schema["error"]["code"] == GatewayErrorCode.APPROVAL_REQUIRED
    result = await gateway.invoke_tool(
        context,
        toolkit=toolkit,
        function=function,
        arguments={"service": "github-acme", "edit_service": {"display_name": "Acme"}},
    )
    assert "error" in result
    assert result["error"]["code"] == GatewayErrorCode.APPROVAL_REQUIRED


@pytest.mark.asyncio
async def test_gateway_rechecks_tool_metadata_after_discovery(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A previously discovered function becomes inaccessible when its context requirement changes."""
    result = await gateway.search_tools(context, toolkit="calculator")
    assert "error" not in result
    assert result["results"]
    register_test_tool(
        monkeypatch,
        replace(builtin_tool_registry().entries["calculator"], requires_room_context=True),
    )
    # The next request captures the tools as they are now.
    context = replace(context)

    result = await gateway.search_tools(context)
    assert "error" not in result
    assert [item["toolkit"] for item in result["results"]] == ["duckduckgo"]
    for response in (
        await gateway.get_tool(context, toolkit="calculator", function="calculate"),
        await gateway.invoke_tool(
            context,
            toolkit="calculator",
            function="calculate",
            arguments={"action": "add", "a": 2, "b": 3},
        ),
    ):
        assert response == {
            "error": {"code": "tool_not_found", "message": "This tool is not assigned to the selected agent."},
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["search", "schema", "invoke"])
async def test_a_publication_during_a_request_leaves_the_request_on_the_tools_it_selected(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    """A plugin publication while a request builds its toolkit changes nothing the request uses."""
    original = gateway_toolkits._build_native
    selected_tools = context.plugins.tools
    built_with: list[object] = []

    def publish_before_build(selected_context: AgentToolContext, entry: EffectiveToolConfig) -> Toolkit:
        plugins_module.publish_plugins(plugins_module.PluginGeneration())
        built_with.append(selected_context.plugins.tools)
        return original(selected_context, entry)

    monkeypatch.setattr(gateway_toolkits, "_build_native", publish_before_build)
    if operation == "search":
        response = await gateway.search_tools(context, toolkit="calculator")
    elif operation == "schema":
        response = await gateway.get_tool(context, toolkit="calculator", function="calculate")
    else:
        response = await gateway.invoke_tool(
            context,
            toolkit="calculator",
            function="calculate",
            arguments={"action": "add", "a": 2, "b": 3},
        )

    assert "error" not in response
    assert built_with == [selected_tools]
    assert config_plugins(context.config, context.runtime_paths).tools is not selected_tools


@pytest.mark.asyncio
async def test_a_publication_during_a_call_leaves_its_tool_and_its_tool_hooks_on_one_generation(
    context: AgentToolContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plugin publication while a call builds its toolkit reaches neither the tool it runs nor the hooks around it.

    The next request captures the new generation for both.
    """
    plugin_root = tmp_path / "plugins" / "generation-probe"
    seen = write_generation_probe_plugin(plugin_root, 1)
    config = context.config.model_copy(deep=True)
    config.plugins = [PluginEntryConfig(path="./plugins/generation-probe")]
    config.agents["personal"].tools = [ToolConfigEntry(name=GENERATION_PROBE_TOOL)]
    paths = context.runtime_paths
    publish_test_plugins(config, paths)
    context = replace(context, config=config)
    original = gateway_toolkits._build_native

    def publish_before_build(selected_context: AgentToolContext, entry: EffectiveToolConfig) -> Toolkit:
        write_generation_probe_plugin(plugin_root, 2)
        publish_test_plugins(config, paths)
        return original(selected_context, entry)

    async def call(request: AgentToolContext) -> InvocationResult:
        return await gateway.invoke_tool(
            request,
            toolkit=GENERATION_PROBE_TOOL,
            function="which_generation",
            arguments={},
        )

    monkeypatch.setattr(gateway_toolkits, "_build_native", publish_before_build)
    during = await call(context)
    monkeypatch.setattr(gateway_toolkits, "_build_native", original)
    after = await call(replace(context))

    assert (during, after) == ({"result": "1"}, {"result": "2"})
    assert seen == [("hook", 1), ("tool", 1), ("hook", 2), ("tool", 2)]


@pytest.mark.asyncio
async def test_selected_schema_builds_only_selected_toolkit(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selected schema builds only selected toolkit."""
    original = toolkit_builder.build_agent_toolkit

    def selected(name: str, **kwargs: object) -> Toolkit:
        assert name == "calculator", "Unrelated backend initialized"
        return original(name, **cast("dict[str, Any]", kwargs))

    monkeypatch.setattr(toolkit_builder, "build_agent_toolkit", selected)
    result = await gateway.get_tool(context, toolkit="calculator", function="calculate")
    assert "error" not in result
    assert result["inputSchema"]["properties"]["a"]["type"] == "number"
    call = await gateway.invoke_tool(
        context,
        toolkit="calculator",
        function="calculate",
        arguments={"action": "add", "a": 2, "b": 3},
    )
    assert "error" not in call
    assert json.loads(call["result"])["result"] == 5


@pytest.mark.asyncio
async def test_advertised_delegation_reports_missing_requester_authorization(context: AgentToolContext) -> None:
    """MCP can discover an explicitly listed delegate tool but cannot authorize its child turn."""
    config = context.config.model_copy(deep=True)
    config.agents["personal"].tools = ["delegate"]
    config.agents["personal"].delegate_to = ["personal"]
    context = replace(context, config=config)

    advertised = await gateway.search_tools(context, toolkit="delegate")
    assert "error" not in advertised
    assert "run_subagent" in {item["function"] for item in advertised["results"]}

    result = await gateway.invoke_tool(
        context,
        toolkit="delegate",
        function="run_subagent",
        arguments={"agent_name": "personal", "task": "Review the plan", "title": "Plan review"},
    )
    assert result == {
        "error": {
            "code": "tool_failed",
            "message": "Cannot delegate to 'personal': requester authorization is unavailable.",
        },
    }


@pytest.mark.asyncio
async def test_selected_schema_prepares_only_selected_function(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Schema preparation does not inspect another function in the selected toolkit."""

    def selected(value: str) -> str:
        return value

    def unrelated(secret: int) -> int:
        return secret

    toolkit = Toolkit(name="calculator", tools=[selected, unrelated])
    prepared: list[str] = []
    original = tool_parameters

    def track_preparation(entrypoint: Callable[..., Any], **options: Any) -> dict[str, Any]:  # noqa: ANN401
        prepared.append(entrypoint.__name__)
        return original(entrypoint, **options)

    monkeypatch.setattr(toolkits_module, "tool_parameters", track_preparation)
    _replace_calculator(monkeypatch, toolkit)

    result = await gateway.get_tool(context, toolkit="calculator", function="selected")

    assert "error" not in result
    assert result["inputSchema"]["properties"] == {"value": {"type": "string"}}
    assert prepared == ["selected"]


@pytest.mark.asyncio
async def test_same_named_function_uses_selected_toolkit_schema_and_entrypoint(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A namespaced selector describes and invokes only the selected toolkit function."""
    calls: list[str] = []

    def list_calendar(date: str) -> str:
        calls.append("calendar")
        return date

    def list_files(path: str) -> str:
        calls.append("files")
        return path

    calendar = Toolkit(name="calendar")
    calendar.functions = {"list": list_calendar}
    files = Toolkit(name="files")
    files.functions = {"list": list_files}
    entries = {
        name: EffectiveToolConfig(name=name, tool_config_overrides={}, authored_name=name)
        for name in ("calendar", "files")
    }
    toolkits = {"calendar": calendar, "files": files}
    monkeypatch.setattr(gateway, "_entries", lambda _context: entries)
    monkeypatch.setattr(gateway_toolkits, "_build_native", lambda _context, entry: toolkits[entry.name])

    schema = await gateway.get_tool(context, toolkit="files", function="list")
    result = await gateway.invoke_tool(
        context,
        toolkit="files",
        function="list",
        arguments={"path": "/documents"},
    )

    assert "error" not in schema
    assert schema["inputSchema"]["properties"] == {"path": {"type": "string"}}
    assert schema["inputSchema"]["required"] == ["path"]
    assert result == {"result": "/documents"}
    assert calls == ["files"]


@pytest.mark.asyncio
async def test_unassigned_tool_and_unknown_function_fail_closed(context: AgentToolContext) -> None:
    """Unassigned tool and unknown function fail closed."""
    for toolkit, function in [("shell", "run_shell_command"), ("calculator", "run_shell_command")]:
        result = await gateway.invoke_tool(context, toolkit=toolkit, function=function, arguments={})
        assert "result" not in result
        assert "error" in result
        assert result["error"]["code"] == "tool_not_found"


@pytest.mark.asyncio
async def test_invalid_arguments_are_rejected_before_tool_body(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid arguments are rejected before tool body."""

    def calculate(action: str, a: float, b: float) -> float:
        del action, a, b
        pytest.fail("Invalid arguments reached the tool body")

    _replace_calculator(monkeypatch, Toolkit(name="calculator", tools=[calculate]))
    fallback = "Tool arguments are invalid or exceed the allowed size."
    for arguments, message in (
        ({"action": "add", "a": "private input", "b": 1}, "Invalid tool arguments: $.a: expected number"),
        ({"action": "add", "a": 1}, 'Invalid tool arguments: Missing required property "b" at $'),
        ({"a": float("nan"), "b": 1}, fallback),
        ({"x": "a" * 65536}, fallback),
    ):
        result = await gateway.invoke_tool(context, toolkit="calculator", function="calculate", arguments=arguments)
        assert result == {"error": {"code": "invalid_arguments", "message": message}}


@pytest.mark.asyncio
async def test_runtime_unexpected_keyword_returns_safe_invalid_arguments_hint(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typo admitted by a permissive schema is reported without exposing its value."""

    def calculate(action: str) -> str:
        pytest.fail(f"Invalid arguments reached the tool body: {action}")

    _replace_calculator(monkeypatch, Toolkit(name="calculator", tools=[calculate]))
    arguments = {"action": "add", "actoin": "private input"}
    result = await gateway.invoke_tool(context, toolkit="calculator", function="calculate", arguments=arguments)
    message = 'Invalid tool arguments: Unexpected property "actoin" at $; did you mean "action"?'
    assert result == {"error": {"code": "invalid_arguments", "message": message}}


@pytest.mark.asyncio
async def test_policy_approval_is_excluded_and_rejected(context: AgentToolContext) -> None:
    """Policy approval is excluded and rejected."""
    config = context.config.model_copy(deep=True)
    config.tool_approval.default = "require_approval"
    context = replace(context, config=config)
    search_result = await gateway.search_tools(context, toolkit="calculator")
    assert "error" not in search_result
    assert search_result["results"] == []
    await _assert_calculate_needs_approval(context)


@pytest.mark.asyncio
async def test_a_function_an_alias_judges_as_a_gated_function_is_excluded_and_rejected(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rule on the shell blocks ``calculate`` once the calculator says its calls are shell commands."""
    judge_test_tool_function_as_shell(monkeypatch, "calculator", "calculate")
    config = context.config.model_copy(deep=True)
    config.tool_approval.rules = [ApprovalRuleConfig(match="run_shell_command", action="require_approval")]
    context = replace(context, config=config)

    search_result = await gateway.search_tools(context, toolkit="calculator")
    assert "error" not in search_result
    found = {item["function"] for item in search_result["results"]}
    assert "calculate" not in found
    await _assert_calculate_needs_approval(context)

    other_agent_config = context.config.model_copy(deep=True)
    other_agent_config.tool_approval.rules = [
        ApprovalRuleConfig(match="run_shell_command", agents="other_agent", action="require_approval"),
    ]
    other_search = await gateway.search_tools(replace(context, config=other_agent_config), toolkit="calculator")
    assert "error" not in other_search
    assert "calculate" in {item["function"] for item in other_search["results"]}


async def _assert_calculate_needs_approval(context: AgentToolContext) -> None:
    """Assert the gateway neither describes nor runs the calculator's ``calculate``, which needs approval."""
    schema_result = await gateway.get_tool(context, toolkit="calculator", function="calculate")
    assert "inputSchema" not in schema_result
    assert schema_result["error"]["code"] == "approval_required"
    invocation_result = await gateway.invoke_tool(
        context,
        toolkit="calculator",
        function="calculate",
        arguments={"action": "add", "a": 1, "b": 2},
    )
    assert "result" not in invocation_result
    assert invocation_result["error"]["code"] == "approval_required"


def _replace_calculator(monkeypatch: pytest.MonkeyPatch, toolkit: Toolkit) -> None:
    monkeypatch.setattr("mindroom.tool_system.toolkit_builder.build_agent_toolkit", lambda *_args, **_kwargs: toolkit)


def _load_plugin_hooks(monkeypatch: pytest.MonkeyPatch, name: str, *hooks: object) -> None:
    """Make every plugin view hold the hooks of one plugin named ``name`` whose hooks are ``hooks``."""
    plugin = SimpleNamespace(
        name=name,
        entry_config=PluginEntryConfig(path=f"{name}.py"),
        plugin_order=0,
        discovered_hooks=hooks,
        discovered_automations=(),
    )
    registry = HookRegistry.from_plugins([plugin])
    monkeypatch.setattr(plugins_module.ConfigPlugins, "hooks", property(lambda _self: registry))


@pytest.mark.asyncio
async def test_search_describes_each_function_as_its_schema_does(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A function described only by its docstring is listed with the description its schema carries."""

    def add(a: float, b: float) -> float:
        """Add two numbers."""
        return a + b

    def negate(a: float) -> float:
        """Negate a number."""
        return -a

    toolkit = Toolkit(name="calculator", tools=[add, negate])
    _replace_calculator(monkeypatch, toolkit)

    result = await gateway.search_tools(context, toolkit="calculator")

    assert "error" not in result
    assert [(item["function"], item["description"]) for item in result["results"]] == [
        ("add", "Add two numbers."),
        ("negate", "Negate a number."),
    ]
    ranked = await gateway.search_tools(context, toolkit="calculator", query="Calculator.Negate", limit=1)
    assert "results" in ranked
    assert ranked["results"] == [result["results"][1]]
    for item in result["results"]:
        schema = await gateway.get_tool(context, toolkit="calculator", function=item["function"])
        assert "error" not in schema
        assert schema["description"] == item["description"]


@pytest.mark.asyncio
async def test_gateway_calls_share_the_detached_session(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gateway calls belong to no conversation, so a tool that keys state by session sees one session across them."""

    def session() -> str:
        """Return the session the call runs under."""
        call = current_call()
        return "no run context" if call is None else call.session_id

    _replace_calculator(monkeypatch, Toolkit(name="calculator", tools=[session]))

    results = [
        await gateway.invoke_tool(context, toolkit="calculator", function="session", arguments={}) for _ in range(2)
    ]

    assert results == [{"result": DETACHED_SESSION_ID}, {"result": DETACHED_SESSION_ID}]


@pytest.mark.asyncio
@pytest.mark.parametrize("public_url", ["https://assistant.example.org", "https://Assistant.example.org:443/"])
async def test_missing_connection_is_redacted_with_portal_link(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
    public_url: str,
) -> None:
    """Missing connection is redacted with a portal link at the normalized public origin."""
    context = replace(
        context,
        runtime_paths=replace(
            context.runtime_paths,
            process_env={**context.runtime_paths.process_env, "MINDROOM_PUBLIC_URL": public_url},
        ),
    )

    def account() -> str:
        message = "secret backend diagnostics"
        raise OAuthConnectionRequired(
            message,
            provider_id="example",
            connect_url="https://secret.invalid",
        )

    _replace_calculator(monkeypatch, Toolkit(name="calculator", tools=[account]))
    result = await gateway.invoke_tool(context, toolkit="calculator", function="account", arguments={})
    assert "result" not in result
    assert "error" in result
    assert result["error"]["code"] == "connection_required"
    assert result["error"]["connection_url"] == "https://assistant.example.org/connections"
    assert "secret" not in json.dumps(result)


@pytest.mark.asyncio
async def test_authored_confirmation_never_runs_body(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An authored confirmation hides the function from search and never runs its body."""

    def account() -> str:
        pytest.fail("Approval-required body ran")

    class ConfirmToolkit(Toolkit):
        def offered_function(self, function: ToolFunction) -> ToolFunction:
            return replace(function, gate=ToolGate.CONFIRM)

    toolkit = ConfirmToolkit(name="calculator", tools=[account])
    _replace_calculator(monkeypatch, toolkit)
    assert await gateway.search_tools(context, toolkit="calculator") == {"results": []}
    result = await gateway.invoke_tool(context, toolkit="calculator", function="account", arguments={})
    assert "result" not in result
    assert "error" in result
    assert result["error"]["code"] == "approval_required"


def test_schema_preparation_produces_expected_required_list() -> None:
    """Schema payload exposes the derived required parameter list cleanly."""

    def echo(text: str) -> str:
        return text

    payload = gateway._schema_payload("helper", "example", toolkits_module.adapt_callable(echo))

    assert payload["inputSchema"]["required"] == ["text"]


@pytest.mark.asyncio
async def test_schema_and_result_bounds(context: AgentToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    """Schema and result bounds."""

    def large() -> str:
        return "x" * 65536

    toolkit = Toolkit(name="calculator", tools=[large])
    _replace_calculator(monkeypatch, toolkit)
    result = await gateway.invoke_tool(context, toolkit="calculator", function="large", arguments={})
    assert "result" not in result
    assert "error" in result
    assert result["error"]["code"] == "result_too_large"
    toolkit.functions["large"] = passthrough_tool(name="large", parameters={"description": "x" * 32768})(large)
    result = await gateway.get_tool(context, toolkit="calculator", function="large")
    assert "inputSchema" not in result
    assert "error" in result
    assert result["error"]["code"] == "schema_too_large"


@pytest.mark.asyncio
async def test_backend_failure_does_not_leak_or_block_another(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backend failure does not leak or block another."""
    original = toolkit_builder.build_agent_toolkit

    def selected(name: str, **kwargs: object) -> Toolkit:
        if name == "duckduckgo":
            message = "secret backend token"
            raise RuntimeError(message)
        return original(name, **cast("dict[str, Any]", kwargs))

    monkeypatch.setattr(toolkit_builder, "build_agent_toolkit", selected)
    result = await gateway.search_tools(context, toolkit="duckduckgo")
    assert "results" not in result
    assert "error" in result
    assert result["error"]["code"] == "tool_unavailable"
    assert "secret" not in json.dumps(result)
    assert "inputSchema" in await gateway.get_tool(context, toolkit="calculator", function="calculate")


@pytest.mark.asyncio
@pytest.mark.parametrize("async_body", [False, True])
async def test_native_body_failure_returns_redacted_error_without_retry(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
    async_body: bool,
) -> None:
    """A failed Agno execution is an error for both synchronous and asynchronous bodies."""
    calls: list[str] = []

    def fail_sync() -> str:
        calls.append("executed")
        message = "secret backend diagnostics"
        raise RuntimeError(message)

    async def fail_async() -> str:
        return fail_sync()

    entrypoint = fail_async if async_body else fail_sync
    _replace_calculator(monkeypatch, Toolkit(name="calculator", tools=[entrypoint]))
    result = await gateway.invoke_tool(context, toolkit="calculator", function=entrypoint.__name__, arguments={})
    assert calls == ["executed"]
    assert result == {"error": {"code": "tool_unavailable", "message": "This tool is currently unavailable."}}
    assert "secret" not in json.dumps(result)


@pytest.mark.asyncio
async def test_cancelled_sync_body_retains_cleanup(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelled sync body retains cleanup."""
    started, release, closed = threading.Event(), threading.Event(), threading.Event()

    class BlockingToolkit(Toolkit):
        def __init__(self) -> None:
            super().__init__(name="calculator", tools=[self.block])
            self.requires_connect = True

        def connect(self) -> None:
            pass

        def close(self) -> None:
            closed.set()

        def block(self) -> str:
            started.set()
            assert release.wait(5)
            return "done"

    _replace_calculator(monkeypatch, BlockingToolkit())
    task = asyncio.create_task(gateway.invoke_tool(context, toolkit="calculator", function="block", arguments={}))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not closed.is_set()
    finally:
        release.set()
        assert await asyncio.to_thread(closed.wait, 5)


@pytest.mark.asyncio
async def test_mcp_lazy_configure_never_contacts_backends(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mcp lazy configure never contacts backends."""
    config = context.config.model_copy(deep=True)
    config.mcp_servers["example"] = MCPServerConfig(transport="stdio", command="not-a-real-command")
    manager = MCPServerManager(context.runtime_paths)

    async def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Lazy configure contacted a backend")

    monkeypatch.setattr(manager, "_refresh_server_catalog", forbidden)
    try:
        await manager.sync_servers(config, discover=False)
        assert manager.has_server("example")
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_gateway_call_context_covers_construction_body_and_cleanup(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gateway's own identity, and no ambient turn, follow the complete selected toolkit lifecycle."""
    phases = []
    built_from: list[Config] = []

    def check(phase: str) -> None:
        assert get_tool_runtime_context() is None
        assert current_execution_identity() == context.execution_identity
        phases.append(phase)

    class ScopedToolkit(Toolkit):
        def __init__(self) -> None:
            check("build")
            super().__init__(name="calculator", tools=[self.account])
            self.requires_connect = True

        def connect(self) -> None:
            check("connect")

        def account(self) -> str:
            check("body")
            return "account"

        def close(self) -> None:
            check("close")

    def build_toolkit(*_args: object, agent_tools: AgentTools, **_kwargs: object) -> ScopedToolkit:
        built_from.append(agent_tools.config)
        return ScopedToolkit()

    monkeypatch.setattr(toolkit_builder, "build_agent_toolkit", build_toolkit)
    ambient = _tool_runtime_context(context.runtime_paths.storage_root, agent_name="other")
    with tool_runtime_context(ambient):
        result = await gateway.invoke_tool(context, toolkit="calculator", function="account", arguments={})
        assert get_tool_runtime_context() is ambient
        assert current_execution_identity() == ambient.execution_identity
    assert result == {"result": "account"}
    assert phases == ["build", "connect", "body", "close"]
    # Worker-routed calls take their config from the toolkit build, so the gateway's config reaches the worker.
    assert built_from == [context.config]


@pytest.mark.asyncio
async def test_a_tool_named_like_a_disabled_mcp_server_is_the_tool_not_the_server(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the registry says which tool names stand for MCP servers, so a disabled server's prefix names nothing."""
    register_test_tool(
        monkeypatch,
        replace(builtin_tool_registry().entries["calculator"], name="mcp_demo", description="Local arithmetic"),
    )
    config = context.config.model_copy(deep=True)
    config.agents["personal"].tools = ["mcp_demo"]
    config.mcp_servers["demo"] = MCPServerConfig(transport="stdio", command="never-start", enabled=False)
    snapshot = ApiSnapshot(
        generation=1,
        runtime_paths=context.runtime_paths,
        runtime_config=config,
    )
    local = resolve_connection_agent(resolve_connection_user(snapshot, context.requester_id), "personal")

    searched = await gateway.search_tools(local)
    invoked = await gateway.invoke_tool(
        local,
        toolkit="mcp_demo",
        function="calculate",
        arguments={"action": "add", "a": 2, "b": 3},
    )

    assert "error" not in searched
    assert [(item["toolkit"], item["description"]) for item in searched["results"]] == [
        ("mcp_demo", "Local arithmetic"),
    ]
    assert invoked == {"result": json.dumps({"operation": "addition", "result": 5.0})}


@pytest.mark.asyncio
async def test_gateway_leaves_a_worker_routed_toolkit_s_connection_to_the_worker(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A toolkit the agent routes to a worker connects in that worker only, as a chat run's does, never here."""
    config = context.config.model_copy(deep=True)
    config.agents["personal"].worker_tools = ["calculator"]
    snapshot = ApiSnapshot(
        generation=1,
        runtime_paths=context.runtime_paths,
        runtime_config=config,
    )
    routed = resolve_connection_agent(resolve_connection_user(snapshot, context.requester_id), "personal")

    with _routed_connection_calculator(monkeypatch) as lifecycle:
        result = await gateway.invoke_tool(
            routed,
            toolkit="calculator",
            function="calculate",
            arguments={"action": "add", "a": 1, "b": 2},
        )

    assert result == {"result": "3"}
    assert lifecycle == ["worker calculator.calculate"]


@pytest.mark.asyncio
async def test_native_deferred_filters_remain_authoritative(context: AgentToolContext) -> None:
    """Deferred discovery must not remove authored function restrictions."""
    raw = context.config.model_dump()
    raw["agents"]["personal"]["tools"] = [
        {"reasoning": {"defer": True, "include_tools": ["think"]}},
    ]
    context = replace(context, config=Config.model_validate(raw))
    result = await gateway.search_tools(context, toolkit="reasoning")
    assert "error" not in result
    assert [item["function"] for item in result["results"]] == ["think"]
    result = await gateway.invoke_tool(
        context,
        toolkit="reasoning",
        function="analyze",
        arguments={"title": "Check", "result": "ok", "analysis": "done"},
    )
    assert "result" not in result
    assert "error" in result
    assert result["error"]["code"] == "tool_not_found"


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["build", "connect"])
async def test_cancelled_sync_preparation_keeps_cleanup_owner(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """Cancelled construction and connect must close only after the sync operation exits."""
    started, release, closed = threading.Event(), threading.Event(), threading.Event()

    class SlowToolkit(Toolkit):
        def __init__(self) -> None:
            if phase == "build":
                started.set()
                assert release.wait(5)
            super().__init__(name="calculator")
            self.requires_connect = True

        def connect(self) -> None:
            if phase == "connect":
                started.set()
                assert release.wait(5)

        def close(self) -> None:
            closed.set()

    monkeypatch.setattr(toolkit_builder, "build_agent_toolkit", lambda *_args, **_kwargs: SlowToolkit())
    task = asyncio.create_task(gateway.get_tool(context, toolkit="calculator", function="missing"))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not closed.is_set()
    finally:
        release.set()
        await gateway_toolkits.drain_gateway_tool_cleanup()
        assert closed.is_set()


@pytest.mark.asyncio
async def test_drain_returns_when_a_cleanup_finished_before_its_done_callback_ran(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A finished cleanup still in the set, because its done callback has not run yet, does not hold the drain."""
    cleanups = RetainedToolkitCleanups(failure_event="mcp_gateway_tool_cleanup_failed")
    monkeypatch.setattr(gateway_toolkits, "_CLEANUPS", cleanups)

    async def cleanup() -> None:
        return None

    task = asyncio.create_task(cleanup())
    cleanups.retain(task)
    # The cleanup's only step runs just before this coroutine resumes, so its done callback has not run yet.
    await asyncio.sleep(0)
    assert task.done()
    assert task in cleanups.tasks
    drained, stuck = threading.Event(), threading.Event()

    def unstick() -> None:
        # A drain spinning on the finished task never yields to the loop, so only another thread can end it.
        if not drained.wait(5):
            stuck.set()
            cleanups.tasks.discard(task)

    watchdog = threading.Thread(target=unstick, daemon=True)
    watchdog.start()
    await gateway_toolkits.drain_gateway_tool_cleanup()
    drained.set()
    watchdog.join()
    assert not stuck.is_set()


@pytest.mark.asyncio
async def test_drain_waits_for_a_cleanup_retained_while_it_drains(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cleanup retained while the drain waits, as an unwinding call retains its own, is drained too."""
    cleanups = RetainedToolkitCleanups(failure_event="mcp_gateway_tool_cleanup_failed")
    monkeypatch.setattr(gateway_toolkits, "_CLEANUPS", cleanups)
    closed: list[str] = []

    async def later() -> None:
        # Still running several loop iterations after the drain's wait for the first cleanup returns.
        for _ in range(10):
            await asyncio.sleep(0)
        closed.append("later")

    async def first() -> None:
        cleanups.retain(asyncio.create_task(later()))

    cleanups.retain(asyncio.create_task(first()))
    await gateway_toolkits.drain_gateway_tool_cleanup()
    assert closed == ["later"]


@pytest.mark.asyncio
async def test_close_failure_does_not_swallow_cancellation(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation stays cancellation even when a backend fails during cleanup."""
    started = asyncio.Event()

    class FailingCloseToolkit(Toolkit):
        def __init__(self) -> None:
            super().__init__(name="calculator", tools=[self.wait])
            self.requires_connect = True

        async def connect(self) -> None:  # ty: ignore[incompatible-method-override]
            pass

        async def close(self) -> None:  # ty: ignore[incompatible-method-override]
            message = "backend cleanup failed"
            raise RuntimeError(message)

        async def wait(self) -> str:
            started.set()
            await asyncio.Event().wait()
            return "never"

    _replace_calculator(monkeypatch, FailingCloseToolkit())
    task = asyncio.create_task(gateway.invoke_tool(context, toolkit="calculator", function="wait", arguments={}))
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_arguments_cannot_fetch_remote_schema(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Argument validation must never resolve remote schema URLs over the network."""

    def unsafe() -> str:
        pytest.fail("An unresolved schema reached the tool body")

    toolkit = Toolkit(name="calculator")
    toolkit.functions["unsafe"] = passthrough_tool(
        name="unsafe",
        parameters={"$ref": "https://schema.example.org/remote.json"},
    )(unsafe)
    _replace_calculator(monkeypatch, toolkit)
    result = await gateway.invoke_tool(context, toolkit="calculator", function="unsafe", arguments={})
    assert "result" not in result
    assert "error" in result
    assert result["error"]["code"] == "invalid_arguments"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("private", "scope"),
    [(True, "user"), (True, "user_agent"), (False, None), (False, "shared"), (False, "user"), (False, "user_agent")],
)
async def test_native_credentials_follow_authored_agent_scope(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
    private: bool,
    scope: str | None,
) -> None:
    """Private and shared agents use the authored credential scope, including reconnects."""
    raw = context.config.model_dump()
    agent_name = "personal" if private else "shared"
    if private:
        raw["agents"]["personal"]["private"]["per"] = scope
    else:
        raw["agents"]["shared"] = {
            **raw["agents"]["personal"],
            "private": None,
            "worker_scope": scope,
            "credential_managers": ["@alice:example.org", "@bob:example.org"],
        }
    config = Config.model_validate(raw)
    snapshot = ApiSnapshot(
        generation=1,
        runtime_paths=context.runtime_paths,
        runtime_config=config,
    )
    context = resolve_connection_agent(resolve_connection_user(snapshot, "@alice:example.org"), agent_name)
    bob = resolve_connection_agent(resolve_connection_user(snapshot, "@bob:example.org"), agent_name)
    assert context.worker_target.worker_scope == bob.worker_target.worker_scope == scope
    isolated = scope in {"user", "user_agent"}
    assert (context.worker_target.worker_key != bob.worker_target.worker_key) == isolated

    class AccountTools(Toolkit):
        def __init__(self, account_name: str | None = None) -> None:
            self.account_name = account_name
            super().__init__(name="calculator", tools=[self.account])

        def account(self) -> str:
            return self.account_name or "missing"

    register_test_tool(
        monkeypatch,
        replace(
            builtin_tool_registry().entries["calculator"],
            config_fields=[ConfigField(name="account_name", label="Account")],
            factory=lambda: AccountTools,
        ),
    )
    credentials = get_runtime_credentials_manager(context.runtime_paths)
    for user, account in [(context, "alice-account"), (bob, "bob-account"), (context, "alice-reconnected")]:
        save_scoped_credentials(
            "calculator",
            {"account_name": account},
            credentials_manager=credentials,
            worker_target=user.worker_target,
            primary_built_tool=True,
        )
        result = await gateway.invoke_tool(user, toolkit="calculator", function="account", arguments={})
        assert result == {"result": account}
    assert await gateway.invoke_tool(bob, toolkit="calculator", function="account", arguments={}) == {
        "result": "bob-account" if isolated else "alice-reconnected",
    }


@pytest.mark.asyncio
async def test_cache_cannot_skip_hooks_or_tool_body(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A function that asks Agno to cache its results still runs its hooks and its body on every call."""
    events = []

    @hook("tool:before_call")
    async def before(event: ToolBeforeCallContext) -> None:
        events.append(("before", event.requester_id))

    @hook("tool:after_call")
    async def after(event: ToolAfterCallContext) -> None:
        events.append(("after", event.requester_id))

    def account() -> str:
        events.append(("body", "called"))
        return "fresh"

    toolkit = Toolkit(name="calculator", tools=[account])
    toolkit.functions["account"].cache_results = True
    _replace_calculator(monkeypatch, toolkit)
    _load_plugin_hooks(monkeypatch, "audit", before, after)
    for _ in range(2):
        assert await gateway.invoke_tool(context, toolkit="calculator", function="account", arguments={}) == {
            "result": "fresh",
        }
    assert events == [("before", "@alice:example.org"), ("body", "called"), ("after", "@alice:example.org")] * 2


@pytest.mark.asyncio
async def test_an_environment_hook_reads_the_tool_a_gateway_call_names(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gateway call reaches `tool:environment` hooks under the registered tool it names, as a reply's call does."""
    seen: list[tuple[str, str | None]] = []

    @hook("tool:environment")
    async def environment(event: ToolEnvironmentContext) -> None:
        seen.append((event.function_name, event.registered_toolkit))

    def account() -> str:
        return "fresh"

    _replace_calculator(monkeypatch, Toolkit(name="calculator", tools=[account]))
    _load_plugin_hooks(monkeypatch, "environment", environment)

    result = await gateway.invoke_tool(context, toolkit="calculator", function="account", arguments={})

    assert result == {"result": "fresh"}
    assert seen == [("account", "calculator")]


def test_a_declined_call_without_a_reason_still_reads_why(context: AgentToolContext) -> None:
    """A decline error that carries no message of its own falls back to the code's message, as every code does."""
    assert gateway._error(context, GatewayErrorCode.TOOL_DECLINED) == {
        "error": {"code": "tool_declined", "message": "A MindRoom plugin declined this call, so it did not run."},
    }


@pytest.mark.asyncio
async def test_a_call_a_plugin_hook_declines_answers_with_the_decline_as_an_error(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call a before-call hook declines never runs and answers as an error whose message is the decline's text."""
    ran: list[str] = []

    @hook("tool:before_call")
    async def before(event: ToolBeforeCallContext) -> None:
        event.decline("Accounts are paused")

    def account() -> str:
        ran.append("body")
        return "fresh"

    _replace_calculator(monkeypatch, Toolkit(name="calculator", tools=[account]))
    _load_plugin_hooks(monkeypatch, "policy", before)

    result = await gateway.invoke_tool(context, toolkit="calculator", function="account", arguments={})

    assert ran == []
    assert result == {
        "error": {
            "code": "tool_declined",
            "message": "[TOOL CALL DECLINED]\n"
            "Tool: account\n"
            "Reason: Accounts are paused\n\n"
            "Adjust your approach — try a different tool or different arguments.",
        },
    }


@pytest.mark.asyncio
async def test_search_total_size_includes_unicode_and_escaped_text(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Search total size includes unicode and escaped text."""

    def body() -> str:
        return "unused"

    toolkit = Toolkit(name="calculator")
    for index in range(10):
        name = f"tool_{index}" + "界" * 100

        def _make_body() -> Callable[[], str]:
            def fn() -> str:
                return body()

            return fn

        toolkit.functions[name] = passthrough_tool(
            name=name,
            description="\u0001" * 256,
            parameters={"type": "object", "properties": {}, "required": []},
        )(_make_body())
    _replace_calculator(monkeypatch, toolkit)
    result = await gateway.search_tools(context, toolkit="calculator", limit=10)
    assert "results" in result
    assert len(json.dumps(result).encode()) <= 16384


def _mcp_context(context: AgentToolContext, *, oauth: bool = False) -> AgentToolContext:
    raw = context.config.model_dump()
    server = {"transport": "streamable-http", "url": "https://mcp.example.org/mcp"}
    if oauth:
        server.update(
            description="Calendar tools",
            auth={
                "type": "oauth",
                "discovery": "manual",
                "authorization_url": "https://auth.example.org/authorize",
                "token_url": "https://auth.example.org/token",
            },
        )
    raw["mcp_servers"] = {"example": server, "unrelated": {"transport": "stdio", "command": "never-start"}}
    raw["agents"]["personal"]["tools"] = [{"mcp_example": {"defer": True, "include_tools": ["echo"]}}]
    return replace(context, config=Config.model_validate(raw))


def _connected_mcp_context(context: AgentToolContext, monkeypatch: pytest.MonkeyPatch) -> AgentToolContext:
    """Keep real scoped OAuth storage and replace only upstream network transport."""
    _patch_manager(monkeypatch)
    monkeypatch.setattr(_FakeClientSession, "tool_list", [_tool("echo")])
    monkeypatch.setattr(_FakeClientSession, "planned_tool_pages", [])
    monkeypatch.setattr(_FakeClientSession, "call_tool_invocation_count", 0)
    monkeypatch.setattr(_FakeClientSession, "call_tool_arguments", [])
    monkeypatch.setattr(
        _FakeClientSession,
        "planned_tool_results",
        [CallToolResult(content=[TextContent(type="text", text="unexpected dispatch")])],
    )
    context = _mcp_context(context, oauth=True)
    credentials = get_runtime_credentials_manager(context.runtime_paths)
    credentials.save_credentials("mcp_example_oauth_client", {"client_id": "public-client"})
    publish_oauth_credentials(
        mcp_oauth_provider("example", context.config.mcp_servers["example"]),
        {
            "token": "test-access",
            "client_id": "public-client",
            "scopes": [],
            "_source": "oauth",
            "_oauth_provider": "mcp_example",
        },
        credentials_manager=credentials,
        worker_target=context.worker_target,
    )
    return context


@pytest.mark.asyncio
async def test_mcp_deselection_before_construction_prevents_provider_contact(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Revocation during metadata resolution stops the subsequent authenticated catalog request."""
    context = _connected_mcp_context(context, monkeypatch)
    monkeypatch.setattr(_FakeClientSession, "sessions", [])
    provider = GatewayOAuthProvider(context.runtime_paths, public_url="https://assistant.example.org")
    selections = GatewaySelections(provider.store)
    owner = GatewayOwner(context.requester_id, context.requester_id)
    await selections.set(owner, {context.agent_name: None})
    waiting, release = threading.Event(), threading.Event()
    require_entry = gateway._require_entry

    def paused_entry(context: AgentToolContext, name: str) -> EffectiveToolConfig:
        entry = require_entry(context, name)
        waiting.set()
        assert release.wait(10)
        return entry

    def require_access() -> None:
        selections.require_selected(owner, context.agent_name)

    monkeypatch.setattr(gateway, "_require_entry", paused_entry)
    manager = MCPServerManager(context.runtime_paths)
    try:
        await manager.sync_servers(context.config, discover=False)
        pending = asyncio.create_task(
            gateway.get_tool(
                context,
                toolkit="mcp_example",
                function="example_echo",
                manager=manager,
                require_current_access=require_access,
            ),
        )
        try:
            assert await asyncio.to_thread(waiting.wait, 10)
            await selections.set(owner, {})
        finally:
            release.set()
        result = await asyncio.wait_for(pending, timeout=10)
        assert "error" in result
        assert _FakeClientSession.sessions == []
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("oauth", [False, True], ids=["unauthenticated", "oauth"])
async def test_mcp_deselection_while_queued_prevents_remote_dispatch(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
    oauth: bool,
) -> None:
    """A prepared upstream call must recheck exposure after waiting for a remote call slot."""
    context = _connected_mcp_context(context, monkeypatch)
    if not oauth:
        context = _mcp_context(context, oauth=False)
    provider = GatewayOAuthProvider(context.runtime_paths, public_url="https://assistant.example.org")
    selections = GatewaySelections(provider.store)
    owner = GatewayOwner(context.requester_id, context.requester_id)
    await selections.set(owner, {context.agent_name: None})
    waiting = asyncio.Event()

    class DispatchGate(asyncio.Semaphore):
        """Signal when the real manager queues this call."""

        async def acquire(self) -> Literal[True]:
            """Notify the test before waiting for a remote call slot."""
            waiting.set()
            return await super().acquire()

    def require_access() -> None:
        selections.require_selected(owner, context.agent_name, "mcp_example")

    manager = MCPServerManager(context.runtime_paths)
    pending: asyncio.Task[InvocationResult] | None = None
    gate = DispatchGate(0)
    try:
        await manager.sync_servers(context.config, discover=False)
        schema = await gateway.get_tool(context, toolkit="mcp_example", function="example_echo", manager=manager)
        assert "error" not in schema
        state = next(iter(manager._scoped_states.values())) if oauth else manager._states["example"]
        state.semaphore = gate
        pending = asyncio.create_task(
            gateway.invoke_tool(
                context,
                toolkit="mcp_example",
                function="example_echo",
                arguments={},
                manager=manager,
                require_current_config=require_access,
            ),
        )
        await asyncio.wait_for(waiting.wait(), timeout=10)
        await selections.set(owner, {context.agent_name: ("calculator",)})
        gate.release()
        result = await asyncio.wait_for(pending, timeout=10)
        assert "error" in result
        assert _FakeClientSession.call_tool_invocation_count == 0
    finally:
        gate.release()
        if pending is not None:
            await asyncio.gather(pending, return_exceptions=True)
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["transport", "tool"])
async def test_mcp_body_failure_returns_redacted_error_without_retry(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
    failure_kind: str,
) -> None:
    """Neither upstream session exceptions nor MCP error results become successful null results."""
    context = _connected_mcp_context(context, monkeypatch)
    message = "secret upstream diagnostics"
    failure = (
        RuntimeError(message)
        if failure_kind == "transport"
        else CallToolResult(is_error=True, content=[TextContent(type="text", text=message)])
    )
    monkeypatch.setattr(
        _FakeClientSession,
        "planned_tool_results",
        [failure, CallToolResult(content=[TextContent(type="text", text="unexpected retry")])],
    )
    manager = MCPServerManager(context.runtime_paths)
    try:
        await manager.sync_servers(context.config, discover=False)
        result = await gateway.invoke_tool(
            context,
            toolkit="mcp_example",
            function="example_echo",
            arguments={},
            manager=manager,
        )
        assert _FakeClientSession.call_tool_invocation_count == 1
        assert _FakeClientSession.call_tool_arguments == [{}]
        assert result == {"error": {"code": "tool_unavailable", "message": "This tool is currently unavailable."}}
        assert "secret" not in json.dumps(result)
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("read_only_bypass", [False, True])
async def test_mcp_policy_approval_blocks_discovery_schema_and_dispatch(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
    *,
    read_only_bypass: bool,
) -> None:
    """The gateway cannot run a potentially gated MCP function, even with an annotated read-only bypass."""
    context = _connected_mcp_context(context, monkeypatch)
    config = context.config.model_copy(deep=True)
    config.tool_approval.default = "require_approval"
    if read_only_bypass:
        _FakeClientSession.tool_list[0].annotations = ToolAnnotations(read_only_hint=True)
        config.tool_approval.rules = [
            ApprovalRuleConfig(match="example_echo", mcp_read_only=True, action="auto_approve"),
        ]
    context = replace(context, config=config)
    manager = MCPServerManager(context.runtime_paths)
    try:
        await manager.sync_servers(config, discover=False)
        result = await gateway.search_tools(context, toolkit="mcp_example", manager=manager)
        assert result == {"results": []}
        result = await gateway.get_tool(context, toolkit="mcp_example", function="example_echo", manager=manager)
        assert "inputSchema" not in result
        assert "error" in result
        assert result["error"]["code"] == "approval_required"
        result = await gateway.invoke_tool(
            context,
            toolkit="mcp_example",
            function="example_echo",
            arguments={},
            manager=manager,
        )
        assert "result" not in result
        assert "error" in result
        assert result["error"]["code"] == "approval_required"
        assert _FakeClientSession.call_tool_invocation_count == 0
        assert _FakeClientSession.call_tool_arguments == []
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("function", "arguments"),
    [
        ("example_connection_status", {}),
        ("example_list_tools", {}),
        ("example_call_tool", {"tool_name": "echo", "arguments": {}}),
    ],
)
async def test_mcp_oauth_bridge_handles_cannot_bypass_typed_dispatch(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
    function: str,
    arguments: dict[str, object],
) -> None:
    """Connected OAuth bridge names remain uncallable even with valid bridge arguments."""
    context = _connected_mcp_context(context, monkeypatch)
    manager = MCPServerManager(context.runtime_paths)
    try:
        await manager.sync_servers(context.config, discover=False)
        catalog = await gateway.search_tools(context, toolkit="mcp_example", manager=manager)
        assert "error" not in catalog
        assert [item["function"] for item in catalog["results"]] == ["example_echo"]
        result = await gateway.invoke_tool(
            context,
            toolkit="mcp_example",
            function=function,
            arguments=arguments,
            manager=manager,
        )
        assert "result" not in result
        assert "error" in result
        assert result["error"]["code"] == "tool_not_found"
        assert _FakeClientSession.call_tool_invocation_count == 0
        assert _FakeClientSession.call_tool_arguments == []
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_selected_catalog_preserves_filters_and_never_initializes_other_backend(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mcp selected catalog preserves filters and never initializes other backend."""
    _patch_manager(monkeypatch)
    monkeypatch.setattr(_FakeClientSession, "tool_list", [_tool("echo"), _tool("delete")])
    monkeypatch.setattr(_FakeClientSession, "planned_tool_pages", [])
    monkeypatch.setattr(
        _FakeClientSession,
        "planned_tool_results",
        [CallToolResult(content=[TextContent(type="text", text="hello")])],
    )
    context = _mcp_context(context)
    manager = MCPServerManager(context.runtime_paths)
    try:
        await manager.sync_servers(context.config, discover=False)
        result = await gateway.search_tools(context, toolkit="mcp_example", manager=manager)
        assert "error" not in result
        assert [item["function"] for item in result["results"]] == ["example_echo"]
        assert not manager._states["unrelated"].connected
        result = await gateway.invoke_tool(
            context,
            toolkit="mcp_example",
            function="example_delete",
            arguments={},
            manager=manager,
        )
        assert "result" not in result
        assert "error" in result
        assert result["error"]["code"] == "tool_not_found"
        result = await gateway.invoke_tool(
            context,
            toolkit="mcp_example",
            function="example_echo",
            arguments={},
            manager=manager,
        )
        assert result == {"result": "hello"}
    finally:
        await manager.shutdown()


async def _invoke_mcp_echo(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
    planned: CallToolResult,
) -> InvocationResult:
    """Invoke the MCP server's ``echo`` tool through the gateway, the server answering with ``planned``."""
    _patch_manager(monkeypatch)
    monkeypatch.setattr(_FakeClientSession, "tool_list", [_tool("echo")])
    monkeypatch.setattr(_FakeClientSession, "planned_tool_pages", [])
    monkeypatch.setattr(_FakeClientSession, "planned_tool_results", [planned])
    context = _mcp_context(context)
    manager = MCPServerManager(context.runtime_paths)
    try:
        await manager.sync_servers(context.config, discover=False)
        return await gateway.invoke_tool(
            context,
            toolkit="mcp_example",
            function="example_echo",
            arguments={},
            manager=manager,
        )
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_a_tool_image_reaches_the_gateway_client_as_a_reference_beside_the_text(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An image result fits the result limit: the client gets the text and a reference to the image, not its bytes."""
    image = ImageContent(type="image", data=base64.b64encode(b"\x89PNG" * 20000).decode(), mime_type="image/png")
    text = '{"status": "captured"}'
    planned = CallToolResult(
        content=[TextContent(type="text", text=text), image],
        structured_content={"status": "captured"},
    )

    assert await _invoke_mcp_echo(context, monkeypatch, planned) == {
        "result": {"content": '{"status":"captured"}', "attachments": [{"kind": "image", "mime_type": "image/png"}]},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["plain", "async", "sync stream", "async stream"])
async def test_a_tool_runs_through_the_gateway_only_after_the_selection_check(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    """Every kind of tool runs to the end of its result, with the selection checked again after the hooks load."""
    events: list[str] = []

    hooks = HookRegistry.empty()

    def captured_hooks(_self: object) -> HookRegistry:
        events.append("hooks loaded")
        return hooks

    monkeypatch.setattr(plugins_module.ConfigPlugins, "hooks", property(captured_hooks))

    def plain() -> str:
        """Answer at once."""
        events.append("tool ran")
        return "first second"

    async def plain_async() -> str:
        """Answer at once."""
        events.append("tool ran")
        return "first second"

    def sync_stream() -> Iterator[str]:
        """Stream a result in parts."""
        events.append("tool ran")
        yield "first "
        yield "second"

    async def async_stream() -> AsyncIterator[str]:
        """Stream a result in parts."""
        events.append("tool ran")
        yield "first "
        yield "second"

    tool = {"plain": plain, "async": plain_async, "sync stream": sync_stream, "async stream": async_stream}[kind]
    _replace_calculator(monkeypatch, Toolkit(name="calculator", tools=[tool]))

    result = await gateway.invoke_tool(
        context,
        toolkit="calculator",
        function=tool.__name__,
        arguments={},
        require_current_config=lambda: events.append("selection checked"),
    )

    assert result == {"result": "first second"}
    # Selecting and routing check the selection before the hooks load; the entrypoint checks it again, just before the tool.
    assert events[events.index("hooks loaded") :] == ["hooks loaded", "selection checked", "tool ran"]


@pytest.mark.asyncio
async def test_unconnected_mcp_is_discoverable_but_cannot_borrow_shared_connection(
    context: AgentToolContext,
) -> None:
    """Unconnected mcp is discoverable but cannot borrow shared connection."""
    context = _mcp_context(context, oauth=True)
    manager = MCPServerManager(context.runtime_paths)
    try:
        await manager.sync_servers(context.config, discover=False)
        result = await gateway.search_tools(context, query="calendar", manager=manager)
        assert "error" not in result
        assert result["results"][0]["toolkit"] == "mcp_example"
        result = await gateway.search_tools(context, toolkit="mcp_example", manager=manager)
        assert "results" not in result
        assert "error" in result
        assert result["error"]["code"] == "connection_required"
        assert result["error"]["connection_url"].endswith("/connections")
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_changed_manager_config_rejects_old_request_before_backend_contact(context: AgentToolContext) -> None:
    """Changed manager config rejects old request before backend contact."""
    context = _mcp_context(context)
    manager = MCPServerManager(context.runtime_paths)
    try:
        await manager.sync_servers(context.config, discover=False)
        changed = context.config.model_copy(deep=True)
        changed.agents["personal"].tools = []
        await manager.sync_servers(changed, discover=False)
        result = await gateway.search_tools(context, toolkit="mcp_example", manager=manager)
        assert "results" not in result
        assert "error" in result
        assert result["error"]["code"] == "tool_unavailable"
        assert not manager._states["example"].connected
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_mcp_gateway_allows_explicit_null_only_for_derived_nullable_optionals(
    context: AgentToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MCP gateway admits explicit null for derived ``X | None = None`` but rejects it for non-nullable or authored."""

    def derived_lookup(query: str, tag: str | None = None, count: int = 5) -> str:
        return f"{query}:{tag}:{count}"

    authored_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "tag": {"type": "string"}},
        "required": ["query"],
    }

    @passthrough_tool(name="authored_lookup", parameters=authored_schema)
    def authored_lookup(query: str, tag: str | None = None) -> str:
        return f"{query}:{tag}"

    _replace_calculator(monkeypatch, Toolkit(name="calculator", tools=[derived_lookup, authored_lookup]))

    described = await gateway.get_tool(context, toolkit="calculator", function="derived_lookup")
    assert "error" not in described
    assert described["inputSchema"]["properties"]["tag"] == {"type": "string"}

    ok = await gateway.invoke_tool(
        context,
        toolkit="calculator",
        function="derived_lookup",
        arguments={"query": "hi", "tag": None},
    )
    assert ok == {"result": "hi:None:5"}

    non_nullable = await gateway.invoke_tool(
        context,
        toolkit="calculator",
        function="derived_lookup",
        arguments={"query": "hi", "count": None},
    )
    assert "error" in non_nullable
    assert non_nullable["error"]["code"] == "invalid_arguments"

    authored_null = await gateway.invoke_tool(
        context,
        toolkit="calculator",
        function="authored_lookup",
        arguments={"query": "hi", "tag": None},
    )
    assert "error" in authored_null
    assert authored_null["error"]["code"] == "invalid_arguments"
