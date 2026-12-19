"""Tests for background-script capability and approval policy."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

import mindroom.tool_system.plugins as plugins_module
import mindroom.tools  # noqa: F401
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.approval.tool_approval import evaluate_tool_approval, tool_may_require_approval
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig
from mindroom.mcp.config import MCPServerConfig
from mindroom.mcp.manager import MCPServerManager
from mindroom.mcp.toolkit import mcp_server_manager_scope
from mindroom.mcp.types import MCPDiscoveredTool, MCPServerCatalog
from mindroom.message_target import MessageTarget
from mindroom.script_runs.models import ScriptToolGrant
from mindroom.script_runs.policy import (
    resolve_current_script_tool,
    resolve_script_launch_grants,
    resolve_script_launch_toolkit_names,
    resolve_workflow_function_key,
)
from mindroom.tool_system import toolkit_builder, toolkits
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.automation_approval import build_automation_approval_config
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import DetachedRequesterContext, DetachedToolRuntime
from mindroom.tool_system.tool_access import ToolKey
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.support.plugins import GENERATION_PROBE_TOOL, publish_test_plugins, write_generation_probe_plugin
from tests.test_dynamic_toolkits import _egress_broker_env
from tests.test_dynamic_toolkits import _runtime_paths as _toolkit_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


def _context_for_config(
    tmp_path: Path,
    config: Config,
    runtime_paths: RuntimePaths | None = None,
) -> ToolRuntimeContext:
    bound_config = bind_runtime_paths(config, runtime_paths or test_runtime_paths(tmp_path))
    return make_test_tool_runtime_context(
        agent_name="general",
        target=MessageTarget.resolve(
            room_id="!room:localhost",
            thread_id="$thread:localhost",
            reply_to_event_id="$event:localhost",
        ),
        requester_id="@user:localhost",
        client=SimpleNamespace(),
        config=bound_config,
        runtime_paths=runtime_paths_for(bound_config),
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        room=None,
        storage_path=None,
    )


@pytest.mark.parametrize("scratch", [False, True], ids=["ordinary", "scratch"])
def test_script_and_workflow_candidates_require_available_worker_routes(tmp_path: Path, *, scratch: bool) -> None:
    """Launch toolkit names and workflow bare names both hide an unavailable ordinary shell."""
    paths = test_runtime_paths(tmp_path)
    env = {**paths.process_env, "MINDROOM_WORKER_BACKEND": "kubernetes"}
    if scratch:
        env["MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE"] = "https://workers.example.org/{worker}"
    config = Config(
        agents={"general": AgentConfig(display_name="General", tools=["shell", "calculator"], worker_tools=["shell"])},
    )
    context = _context_for_config(tmp_path, config, replace(paths, process_env=env))

    names = resolve_script_launch_toolkit_names(context)
    shell = resolve_workflow_function_key(context, "run_shell_command", persona_tools=None)
    assert "calculator" in names
    assert ("shell" in names, shell) == ((False, None) if scratch else (True, ToolKey("shell", "run_shell_command")))


def test_launch_grants_resolve_defaults_implied_tools_and_function_filter(tmp_path: Path) -> None:
    """The snapshot uses the ordinary resolved toolkit surface and its final function filter."""
    context = _context_for_config(
        tmp_path,
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General Agent",
                    tools=["matrix_message", "workflow"],
                ),
            },
            defaults=DefaultsConfig(tools=["calculator"]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5")},
        ),
    )
    context = replace(
        context,
        tool_function_filter=lambda function: function.name in {"matrix_message", "attachment", "calculate"},
    )

    grants = resolve_script_launch_grants(context)

    assert grants == (
        ScriptToolGrant("matrix_message", "matrix_message"),
        ScriptToolGrant("calculator", "calculate"),
        ScriptToolGrant("attachments", "attachment"),
    )
    assert all(grant.toolkit_name != "workflow" for grant in grants)


@pytest.mark.asyncio
async def test_detached_oauth_mcp_workflow_uses_requester_cached_catalog(tmp_path: Path) -> None:
    """Resolve a published OAuth name with the detached invocation's worker target."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={"general": AgentConfig(display_name="General", tools=["mcp_echo"], worker_scope="user")},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="openai", id="test-model")},
            mcp_servers={
                "echo": MCPServerConfig(
                    transport="streamable-http",
                    url="https://catalog.example.test/mcp",
                    auth={"type": "oauth"},
                ),
            },
        ),
        paths,
    )
    requester = "@alice:localhost"
    authority = DetachedRequesterContext(
        requester,
        config,
        paths,
        AgentReplyMembershipIndex(),
        lambda: config,
        None,
        plugins=config_plugins(config, paths),
    )
    identity = ToolExecutionIdentity("headless", "general", requester, None, None, None, "headless:" + "1" * 32)
    context = DetachedToolRuntime(authority, identity)
    manager = MCPServerManager(paths)
    await manager.sync_servers(config, discover=False)
    state = manager._states["echo"]
    provider_id = state.oauth_provider_id
    assert provider_id is not None
    key = manager._scope_session_key(state, context.worker_target(), provider_id=provider_id)
    catalog = MCPServerCatalog(
        server_id="echo",
        tool_name="mcp_echo",
        tool_prefix="echo",
        tools=(MCPDiscoveredTool("echo", "echo_echo", "Echo text", {"type": "object"}, None),),
        instructions=None,
        catalog_hash="catalog",
    )
    with mcp_server_manager_scope(manager):
        assert resolve_workflow_function_key(context, "echo_echo", persona_tools=None) is None
        manager._scoped_states[key] = replace(state, catalog=catalog)
        resolved = resolve_workflow_function_key(context, "echo_echo", persona_tools=None)
        assert resolved == ToolKey("mcp_echo", "echo_echo")


def echo(text: str) -> str:
    """Echo text."""
    return text


def other(text: str) -> str:
    """Echo text under another name."""
    return text


def _context_captured_before_the_probe_broke(tmp_path: Path) -> ToolRuntimeContext:
    """Return a context that captured the generation probe's plugin before a publication in which it no longer loads."""
    paths = test_runtime_paths(tmp_path)
    plugin_root = paths.config_dir / "plugins" / "generation-probe"
    write_generation_probe_plugin(plugin_root, 1)
    config = Config(
        agents={"general": AgentConfig(display_name="General", tools=[GENERATION_PROBE_TOOL])},
        defaults=DefaultsConfig(tools=[]),
        plugins=["./plugins/generation-probe"],
        models={"default": ModelConfig(provider="openai", id="test-model")},
    )
    publish_test_plugins(bind_runtime_paths(config, paths), paths)
    context = _context_for_config(tmp_path, config, paths)
    (plugin_root / "tools.py").write_text(
        "raise RuntimeError('broken after the context captured it')\n",
        encoding="utf-8",
    )
    plugins_module.publish_plugins(plugins_module.prepare_plugins(context.config, paths))
    return context


def test_launch_grants_come_from_the_plugins_the_turn_captured(tmp_path: Path) -> None:
    """A publication after the turn captured its plugins leaves the script's grants on the turn's generation."""
    context = _context_captured_before_the_probe_broke(tmp_path)

    assert resolve_script_launch_grants(context) == (ScriptToolGrant(GENERATION_PROBE_TOOL, "which_generation"),)


def test_launch_and_call_filters_see_the_toolkit_each_function_is_granted_from(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A context's filter reads the authored toolkit of each granted function, not Agno's name for the toolkit."""
    context = _context_for_config(
        tmp_path,
        Config(
            agents={"general": AgentConfig(display_name="General Agent", tools=["calculator"])},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5-5")},
        ),
    )
    context = replace(
        context,
        tool_function_filter=lambda function: (function.toolkit, function.name) == ("calculator", "echo"),
    )

    def build_toolkit(_tool_name: str, **_kwargs: object) -> Toolkit:
        # The toolkit's own name differs from the configured one the grant names.
        return Toolkit(name="arithmetic", tools=[echo])

    monkeypatch.setattr(toolkit_builder, "build_agent_toolkit", build_toolkit)

    assert resolve_script_launch_grants(context) == (ScriptToolGrant("calculator", "echo"),)
    assert resolve_current_script_tool(context, ScriptToolGrant("calculator", "echo")) is not None


def test_script_filters_see_an_implied_tools_function_under_the_authored_toolkit(tmp_path: Path) -> None:
    """An implied tool's functions name the authored tool that implies it, as an agent's build offers them."""
    context = _context_for_config(
        tmp_path,
        Config(
            agents={"general": AgentConfig(display_name="General Agent", tools=["matrix_message"])},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5-5")},
        ),
    )
    context = replace(
        context,
        tool_function_filter=lambda function: (function.toolkit, function.name) == ("matrix_message", "attachment"),
    )

    assert resolve_script_launch_grants(context) == (ScriptToolGrant("attachments", "attachment"),)
    assert resolve_current_script_tool(context, ScriptToolGrant("attachments", "attachment")) is not None


@pytest.mark.parametrize(
    "tools",
    [
        [{"shell": {"enable_run_shell_command": False}}, "openclaw_compat"],
        ["openclaw_compat", {"shell": {"enable_run_shell_command": False}}],
    ],
)
def test_launch_grants_preserve_concrete_overrides_over_preset_in_any_order(
    tmp_path: Path,
    tools: list[object],
) -> None:
    """A directly authored concrete toolkit owns its preset-expanded child in either order."""
    context = _context_for_config(
        tmp_path,
        Config(
            agents={"general": AgentConfig(display_name="General Agent", tools=tools)},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5")},
        ),
    )

    grants = resolve_script_launch_grants(context)

    assert ScriptToolGrant("filesystem", "read_file") in grants
    assert all(grant.toolkit_name != "shell" for grant in grants)


def test_launch_grants_exclude_stateful_browser_toolkit(tmp_path: Path) -> None:
    """Background calls reject browser state that cannot survive per-call toolkit rebuilding."""
    context = _context_for_config(
        tmp_path,
        Config(
            agents={"general": AgentConfig(display_name="General Agent", tools=["browser"])},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5")},
        ),
    )

    grants = resolve_script_launch_grants(context)

    assert all(grant.toolkit_name != "browser" for grant in grants)


@pytest.mark.parametrize("broker_on", [False, True])
def test_launch_toolkits_include_egress_credentials_only_while_the_broker_is_on(
    tmp_path: Path,
    *,
    broker_on: bool,
) -> None:
    """With the broker off a background script is not offered the egress credentials tool its agent lists."""
    context = _context_for_config(
        tmp_path,
        Config(
            agents={"general": AgentConfig(display_name="General Agent", tools=["calculator", "egress_credentials"])},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5")},
        ),
        _toolkit_runtime_paths(tmp_path, **_egress_broker_env(broker_on=broker_on)),
    )

    names = resolve_script_launch_toolkit_names(context)

    assert "calculator" in names
    assert ("egress_credentials" in names) is broker_on


def test_egress_service_edit_cannot_be_granted_to_a_script_or_workflow(tmp_path: Path) -> None:
    """Listing remains available, but the edit's own approval card requires a managed conversation job."""
    context = _context_for_config(
        tmp_path,
        Config(
            agents={"general": AgentConfig(display_name="General Agent", tools=["egress_credentials"])},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5")},
        ),
        _toolkit_runtime_paths(tmp_path, **_egress_broker_env(broker_on=True)),
    )
    list_credentials = ScriptToolGrant("egress_credentials", "list_egress_credentials")
    edit_service = ScriptToolGrant("egress_credentials", "edit_egress_service")

    grants = resolve_script_launch_grants(context)
    assert list_credentials in grants
    assert edit_service not in grants
    for run_kind in ("script", "workflow"):
        assert resolve_current_script_tool(context, list_credentials, run_kind=run_kind) is not None
        assert resolve_current_script_tool(context, edit_service, run_kind=run_kind) is None


@pytest.mark.parametrize("restricted", ["agent_manager", "contacts", "skill_manage", "workflow"])
def test_launch_grants_exclude_chat_only_tools(tmp_path: Path, restricted: str) -> None:
    """Like self_config, these stay with the agent's chat even when the agent lists them.

    A plain script starts no workflow run: its calls have no turn whose tool ceiling the run would keep.
    """
    context = _context_for_config(
        tmp_path,
        Config(
            agents={"general": AgentConfig(display_name="General Agent", tools=["calculator", restricted])},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5-5")},
        ),
    )

    grants = resolve_script_launch_grants(context)

    assert ScriptToolGrant("calculator", "calculate") in grants
    assert all(grant.toolkit_name != restricted for grant in grants)


def test_launch_grants_exclude_claude_agent(tmp_path: Path) -> None:
    """Script calls have no conversation to charge, so claude_agent stays with the agent's chat."""
    context = _context_for_config(
        tmp_path,
        Config(
            agents={"general": AgentConfig(display_name="General Agent", tools=["calculator", "claude_agent"])},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5-5")},
        ),
    )

    grants = resolve_script_launch_grants(context)

    assert ScriptToolGrant("calculator", "calculate") in grants
    assert all(grant.toolkit_name != "claude_agent" for grant in grants)


def test_launch_grants_exclude_slack(tmp_path: Path) -> None:
    """A script's calls rebuild the tool context without the turn's hook source, so Slack writes stay in chat."""
    context = _context_for_config(
        tmp_path,
        Config(
            agents={"general": AgentConfig(display_name="General Agent", tools=["calculator", "slack"])},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5-5")},
        ),
    )

    grants = resolve_script_launch_grants(context)

    assert ScriptToolGrant("calculator", "calculate") in grants
    assert all(grant.toolkit_name != "slack" for grant in grants)
    assert "slack" not in resolve_script_launch_toolkit_names(context)
    assert resolve_current_script_tool(context, ScriptToolGrant("slack", "slack_send")) is None


def test_launch_grants_leave_out_a_function_that_can_stop_the_run(tmp_path: Path) -> None:
    """A script's call answers the script, never the run, so the model switch is no call a script can make."""
    context = _context_for_config(
        tmp_path,
        Config(
            agents={"general": AgentConfig(display_name="General Agent", tools=["thread_model"])},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5-5")},
        ),
    )

    grants = resolve_script_launch_grants(context)

    assert ScriptToolGrant("thread_model", "thread_model") not in grants
    assert all(grant.toolkit_name != "thread_model" for grant in grants)
    assert resolve_current_script_tool(context, ScriptToolGrant("thread_model", "thread_model")) is None


def test_requested_toolkit_is_revoked_when_the_agent_is_removed(tmp_path: Path) -> None:
    """Hot reload removals revoke grants without consulting the launch config again."""
    context = _context_for_config(
        tmp_path,
        Config(
            agents={"general": AgentConfig(display_name="General Agent", tools=["calculator"])},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5")},
        ),
    )
    removed = bind_runtime_paths(
        Config(
            agents={},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5")},
        ),
        context.runtime_paths,
    )
    context = replace(context, config_provider=lambda: removed)

    assert resolve_current_script_tool(context, ScriptToolGrant("calculator", "calculate")) is None


def test_requested_toolkit_returns_the_granted_live_function(tmp_path: Path) -> None:
    """The broker executes the one live toolkit that still exposes its launch grant."""
    context = _context_for_config(
        tmp_path,
        Config(
            agents={"general": AgentConfig(display_name="General Agent", tools=["calculator"])},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5")},
        ),
    )
    context = replace(context, tool_function_filter=lambda function: function.name == "calculate")

    resolved = resolve_current_script_tool(context, ScriptToolGrant("calculator", "calculate"))

    assert resolved is not None
    assert resolved.function.name == "calculate"


def test_a_requested_toolkit_comes_from_the_plugins_the_call_s_context_captured(tmp_path: Path) -> None:
    """A publication after the call's context captured its plugins leaves its toolkit on the generation of its hooks."""
    context = _context_captured_before_the_probe_broke(tmp_path)

    resolved = resolve_current_script_tool(context, ScriptToolGrant(GENERATION_PROBE_TOOL, "which_generation"))

    assert resolved is not None
    assert resolved.toolkit.name == GENERATION_PROBE_TOOL


def test_requested_toolkit_builds_only_the_granted_toolkit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dispatching one grant must not construct unrelated eligible toolkits."""
    context = _context_for_config(
        tmp_path,
        Config(
            agents={"general": AgentConfig(display_name="General Agent", tools=["calculator", "website"])},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5")},
        ),
    )
    built: list[str] = []
    original_build = toolkit_builder.build_agent_toolkit

    def recording_build(tool_name: str, **kwargs: object) -> Toolkit | None:
        built.append(tool_name)
        return original_build(tool_name, **kwargs)

    monkeypatch.setattr(toolkit_builder, "build_agent_toolkit", recording_build)

    assert resolve_current_script_tool(context, ScriptToolGrant("calculator", "calculate")) is not None
    assert built == ["calculator"]


def test_a_call_adapts_only_its_granted_function(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each call checks its one function, so a large toolkit costs a call no more than a small one."""
    context = _context_for_config(
        tmp_path,
        Config(
            agents={"general": AgentConfig(display_name="General Agent", tools=["calculator"])},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="anthropic", id="claude-sonnet-5-5")},
        ),
    )

    def build_toolkit(tool_name: str, **_kwargs: object) -> Toolkit:
        return Toolkit(
            name=tool_name,
            tools=[echo, other],
        )

    adapted: list[str] = []
    adapt = toolkits._adapt_function

    def counting_adapt(
        toolkit: Toolkit,
        name: str,
        *,
        key: str | None = None,
        registered: str | None = None,
    ) -> object:
        adapted.append(name)
        return adapt(toolkit, name, key=key, registered=registered)

    monkeypatch.setattr(toolkit_builder, "build_agent_toolkit", build_toolkit)
    monkeypatch.setattr(toolkits, "_adapt_function", counting_adapt)

    resolved = resolve_current_script_tool(context, ScriptToolGrant("calculator", "echo"))

    assert resolved is not None
    assert adapted == ["echo"]
    assert (resolved.function.name, resolved.function.toolkit, resolved.function.registered_toolkit) == (
        "echo",
        "calculator",
        "calculator",
    )


@pytest.mark.asyncio
async def test_background_approval_overlay_never_preapproves_system_mutation(tmp_path: Path) -> None:
    """Wildcard automation preapproval excludes system-mutating toolkit owners."""
    config = Config.model_validate(
        {
            "tool_approval": {
                "rules": [{"match": "update_config", "action": "require_approval"}],
            },
        },
    )
    function_owners = {
        "read_url": frozenset({"website"}),
        "update_config": frozenset({"config_manager"}),
    }

    resolved = build_automation_approval_config(
        config,
        function_owners=function_owners,
        preapproved_toolkits=frozenset({"*"}),
        never_preapprove_toolkits=frozenset({"claude_agent", "config_manager", "scheduler"}),
    )

    paths = test_runtime_paths(tmp_path)
    read_requires_approval, _ = await evaluate_tool_approval(resolved, paths, "read_url", {}, "general", None)
    update_requires_approval, _ = await evaluate_tool_approval(resolved, paths, "update_config", {}, "general", None)
    assert not read_requires_approval
    assert update_requires_approval


def test_background_approval_overlay_keeps_colliding_owner_gated() -> None:
    """A bare function collision cannot leak one toolkit's preapproval to another owner."""
    config = Config()
    function_owners = {
        "read_file": frozenset({"python", "file"}),
        "run_python_code": frozenset({"python"}),
    }

    resolved = build_automation_approval_config(
        config,
        function_owners=function_owners,
        preapproved_toolkits=frozenset({"python"}),
        never_preapprove_toolkits=frozenset(),
    )

    assert tool_may_require_approval(resolved, "read_file") is True
    assert tool_may_require_approval(resolved, "run_python_code") is False
