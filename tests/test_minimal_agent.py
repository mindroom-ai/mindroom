"""Minimal presentation offers only Bash, and its catalog and grant are bound only by a managed attempt."""

# ruff: noqa: ANN001, ANN002, ANN003, ANN202, ARG001, D103, PLR0915

import time
from dataclasses import replace
from pathlib import Path
from typing import Literal
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from mindroom import agents, ai
from mindroom.agent_cli import minimal_agent
from mindroom.agent_cli.bash import minimal_bash_toolkit
from mindroom.agent_cli.context import minimal_system_message
from mindroom.agent_cli.lifetime import response_cli_lifetime
from mindroom.agent_cli.minimal_agent import (
    minimal_attempt,
    minimal_context_documents,
    minimal_turn,
    prepare_minimal_catalog,
    presented_build,
)
from mindroom.agent_cli.protocol import ToolCallOperation, ToolDescribeOperation, ToolListOperation
from mindroom.agent_cli.session import (
    MAX_CLI_GRANT_LIFETIME_NS,
    CliAuthenticationError,
    CliOperationError,
    TurnToolRegistry,
)
from mindroom.agent_cli.shell_contract import AgentCliShellEnv
from mindroom.agent_loop.model_loop import NO_HOOKS
from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.spec import RunContext
from mindroom.agent_modes import resolve_agent_mode, set_agent_mode
from mindroom.config.agent import AgentConfig, RoomConfig
from mindroom.config.generated_agents import GeneratedAgentInfo
from mindroom.config.main import Config
from mindroom.config.models import BackgroundToolJobsConfig, ModelConfig
from mindroom.constants import primary_records_dir, resolve_runtime_paths
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.dispatch_source import HOOK_SOURCE_KIND
from mindroom.entity_resolution import entity_identity_registry
from mindroom.error_handling import MinimalModeUnavailableError, describe_reply_error
from mindroom.hooks.enrichment import is_transient_context
from mindroom.hooks.types import EnrichmentItem
from mindroom.llm.events import RunFinished
from mindroom.llm.messages import Message, system_text
from mindroom.llm.provider import DeferredTools
from mindroom.memory.functions import MemoryPromptParts
from mindroom.owner_run_options import OwnerRun, OwnerRunOption, resolve_owner_run
from mindroom.reply_turn.enrichment import absent_mentioned_entities_items
from mindroom.run_storage import RunStorage
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.store import ConversationStore, persist_to
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system import agent_tools, toolkit_builder
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.invocation import ToolCallContext, execute_tool_call
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.settings import resolve_tool_settings
from mindroom.tool_system.tool_access import ToolKey, UnknownToolError
from mindroom.turn_restrictions import TurnRestrictions
from tests.access_schema_support import membership_index, with_responder_access
from tests.identity_helpers import persist_entity_accounts
from tests.minimal_agent_fixtures import (  # noqa: F401 - agent_cli_api is a pytest fixture
    ScriptedProvider,
    agent_cli_api,
    cli_window,
    install_scripted_shell,
    offered_tools,
    settled_receipt,
    shell_cli_owner,
)
from tests.scripted_agent_helpers import registered_toolkit
from tests.support.turn_inputs import request_envelope
from tests.support.turn_mocks import install_model_providers
from tests.support.turn_preparation import prepare_agent_and_prompt_for_test
from tests.test_agent_cli_authority import _runtime_context, _turn_context
from tests.turn_model_helpers import turn_model


def _function_names(build) -> list[str]:
    return [function.name for toolkit in build.spec.toolkits for function in toolkit.functions]


def _turn(build):
    return minimal_turn(build, session_preamble="", transient_memory="", system_enrichment=(), transient_enrichment=())


def _session(runtime) -> ConversationSession:
    return ConversationSession(session_id=runtime.session_id, kind="agent", owner_id="helper")


async def _attempt(
    build,
    runtime,
    session: ConversationSession,
    *,
    store: ConversationStore | None = None,
    run_id: str = "generation-1",
):
    """Bind one managed minimal attempt of ``build`` as a reply does, returning the run's spec, hooks, and context."""
    run = RunContext(
        run_id=run_id,
        user_id=runtime.requester_id,
        session=session,
    )
    spec, hooks = await minimal_attempt(
        build,
        replace(build.spec, system_messages=_turn(build).system_messages),
        NO_HOOKS,
        run=run,
        storage=RunStorage(store, session, None),
        response_context=_turn_context(),
        context_documents=minimal_context_documents(build),
        delegation_depth=0,
        refresh_scheduler=None,
    )
    return spec, hooks, run


async def _run_attempt(
    build,
    runtime,
    session: ConversationSession,
    prompt: str,
    *,
    store: ConversationStore | None = None,
    run_id: str = "generation-1",
):
    """Run one minimal attempt on the owned loop, saving into ``store`` when given, and return its terminal record."""
    spec, hooks, run = await _attempt(build, runtime, session, store=store, run_id=run_id)
    events = run_agent(
        spec,
        [Message(role="user", content=prompt)],
        ctx=run,
        hooks=hooks,
        persist=persist_to(store, session) if store is not None else None,
        request_template=build.request_template,
    )
    record = None
    async for event in events:
        if isinstance(event, RunFinished):
            record = event.record
    assert record is not None
    return record


def test_explicit_mode_keeps_standard_factory_default(tmp_path: Path) -> None:
    config = Config(
        models={"default": ModelConfig(provider="openai", id="test-model")},
        agents={
            "helper": AgentConfig(
                display_name="Helper",
                role="Long authored role",
                instructions=["Long authored instruction"],
                minimal_instructions=["Required short rule"],
                tools=["shell", {"filesystem": {"defer": True}}],
            ),
        },
    )
    runtime = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    persist_entity_accounts(config, runtime)
    standard = agents.create_agent(
        "helper",
        config,
        runtime,
        None,
        knowledge=None,
        model=turn_model(config, runtime, "helper"),
        plugins=config_plugins(config, runtime),
    )
    minimal = agents.create_agent(
        "helper",
        config,
        runtime,
        None,
        agent_mode="minimal",
        tool_names=("shell", "filesystem.read_file"),
        knowledge=None,
        model=turn_model(config, runtime, "helper"),
        plugins=config_plugins(config, runtime),
    )
    assert standard.surface.mode == "standard"
    assert standard.surface.minimal_instructions == ()
    turn = _turn(minimal)
    system = system_text(turn.system_messages)
    assert "Required short rule" in system
    assert "Long authored role" not in system
    assert "Long authored instruction" not in system
    assert turn.context_documents["role"].endswith("Long authored role")
    assert "Long authored instruction" in turn.context_documents["instructions"]
    assert _function_names(presented_build(minimal)) == ["bash"]
    assert not minimal.surface.deferred
    assert {"read_file", "write_file"}.intersection(_function_names(minimal)) == {"read_file"}


def test_minimal_mode_with_background_jobs_keeps_its_shell_command(tmp_path: Path) -> None:
    """Background jobs leave minimal Bash its shell's run function, including its kill_after argument."""
    config = Config(
        models={"default": ModelConfig(provider="openai", id="test-model")},
        agents={"helper": AgentConfig(display_name="Helper", tools=["shell"])},
        background_tool_jobs=BackgroundToolJobsConfig(enabled=True),
    )
    runtime = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    persist_entity_accounts(config, runtime)
    minimal = agents.create_agent(
        "helper",
        config,
        runtime,
        None,
        agent_mode="minimal",
        knowledge=None,
        model=turn_model(config, runtime, "helper"),
        plugins=config_plugins(config, runtime),
    )

    functions = {function.name: function for toolkit in minimal.spec.toolkits for function in toolkit.functions}
    assert "run_shell_command" in functions
    assert "kill_after" in functions["run_shell_command"].parameters["properties"]


@pytest.mark.parametrize("delegation_depth", [0, 1])
@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (ImportError("No module named 'praw'"), "No module named 'praw'"),
        (ValueError("Tool requires a separate service."), "Tool requires a separate service"),
        (TimeoutError(), "TimeoutError"),
    ],
)
def test_toolkit_construction_failure_keeps_minimal_recovery_hint(
    tmp_path,
    monkeypatch,
    failure,
    reason,
    delegation_depth,
) -> None:
    runtime = _runtime_context(tmp_path)
    runtime.config.agents["helper"] = AgentConfig(
        display_name="Helper",
        tools=["shell", "calculator"],
        memory_backend="file",
    )
    original = get_tool_by_name

    def load(tool_name, *args, **kwargs):
        if tool_name == "calculator":
            raise failure
        return original(tool_name, *args, **kwargs)

    monkeypatch.setattr(toolkit_builder, "get_tool_by_name", load)
    identity = runtime.execution_identity
    with pytest.raises(MinimalModeUnavailableError) as raised:
        agents.create_agent(
            "helper",
            runtime.config,
            runtime.runtime_paths,
            identity,
            agent_mode="minimal",
            delegation_depth=delegation_depth,
            knowledge=None,
            model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
            plugins=config_plugins(runtime.config, runtime.runtime_paths),
        )

    message = describe_reply_error(raised.value).plain_text
    assert f"⚠️ {reason}. " in message
    # A minimal subagent's caller starts a standard child; a conversation switches mode.
    assert ("Start a new subagent without minimal." if delegation_depth else "/mode helper standard") in message
    assert raised.value.__cause__ is failure

    standard = agents.create_agent(
        "helper",
        runtime.config,
        runtime.runtime_paths,
        identity,
        knowledge=None,
        model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
        plugins=config_plugins(runtime.config, runtime.runtime_paths),
    )
    functions = _function_names(standard)
    assert "run_shell_command" in functions
    assert "calculate" not in functions


@pytest.mark.parametrize("memory_backend", ["file", "mem0"])
def test_context_files_remain_complete_and_notes_untouched(
    tmp_path: Path,
    memory_backend: Literal["file", "mem0"],
) -> None:
    notes = tmp_path / "agents/helper/workspace/context/notes.md"
    notes.parent.mkdir(parents=True)
    notes.write_text("full-content-" * 2000)
    workspace = notes.parent.parent
    (workspace / "MEMORY.md").write_text("Remember the existing memory entrypoint.")
    (workspace / "memory").mkdir()
    (workspace / "memory/2026-09-22.md").write_text("Remember the existing daily memory.")
    config = Config(
        models={"default": ModelConfig(provider="openai", id="test-model")},
        agents={
            "helper": AgentConfig(
                display_name="Helper",
                role="role",
                memory_backend=memory_backend,
                context_files=["context/notes.md", "missing.md"],
                tools=["shell"],
            ),
        },
    )
    config.defaults.max_preload_file_chars = 1000
    runtime = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    persist_entity_accounts(config, runtime)
    minimal = agents.create_agent(
        "helper",
        config,
        runtime,
        None,
        agent_mode="minimal",
        knowledge=None,
        model=turn_model(config, runtime, "helper"),
        plugins=config_plugins(config, runtime),
    )
    turn = _turn(minimal)
    system = system_text(turn.system_messages)
    policy = minimal.surface.output_file_policy
    # Every agent works in its own workspace, so Bash can read its context files there whatever its memory backend.
    assert "context/notes.md" in system
    assert policy.workspace_root / "context/notes.md" == notes
    if memory_backend == "file":
        memory_line = next(line for line in system.splitlines() if line.startswith("File memory: "))
        entrypoint, directory = [policy.workspace_root / path for path in memory_line.split("`")[1::2]]
        assert entrypoint.read_text() == "Remember the existing memory entrypoint."
        assert (directory / "2026-09-22.md").read_text() == "Remember the existing daily memory."
    else:
        assert "File memory:" not in system
    assert "missing.md" not in system
    assert str(tmp_path) not in system
    assert "full-content-" not in system
    assert notes.read_text() in turn.context_documents.values()
    assert all(not key.startswith("/") and ".." not in key for key in turn.context_documents)
    assert notes.read_text() == "full-content-" * 2000


@pytest.mark.parametrize("instructions", [[], ["Follow the concise deployment guide."]])
def test_minimal_prompt_keeps_context_with_custom_instructions(instructions: list[str]) -> None:
    message = minimal_system_message(
        agent_name="helper",
        display_name="Helper",
        toolkit_names=["shell", "file"],
        instructions=instructions,
        context_files=["SOUL.md", "context/notes.md"],
    )
    assert "minimal mode" in message
    assert "mindroom-agent --help" in message
    assert "mindroom-agent tools call TOOLKIT.FUNCTION '<json>'" in message
    assert "SOUL.md" in message
    assert "context/notes.md" in message
    if instructions:
        assert message.endswith(instructions[0])


def test_minimal_context_roster_is_bounded() -> None:

    message = minimal_system_message(
        agent_name="helper",
        display_name="Helper",
        toolkit_names=["tool" + str(number) for number in range(1000)],
        instructions=[],
    )
    assert len(message) < 2600
    assert "1000 toolkits" in message


def test_minimal_context_file_list_is_bounded() -> None:
    message = minimal_system_message(
        agent_name="helper",
        display_name="Helper",
        toolkit_names=[],
        instructions=[],
        context_files=[f"context/document-{number}.md" for number in range(1000)],
    )
    assert len(message) < 2600
    assert "1000 context files" in message
    assert "mindroom-agent context list" in message


@pytest.mark.asyncio
async def test_minimal_attempt_requires_managed_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse missing Matrix ownership before preparing any toolkit."""

    def unexpected_preparation(*_args, **_kwargs):
        pytest.fail("Matrix ownership must be checked before preparing its tool catalog")

    monkeypatch.setattr(minimal_agent, "prepare_minimal_catalog", unexpected_preparation)
    runtime = _runtime_context(tmp_path)
    runtime.config.agents["helper"] = AgentConfig(display_name="Helper", tools=["shell"], memory_backend="file")
    build = agents.create_agent(
        "helper",
        runtime.config,
        runtime.runtime_paths,
        runtime.execution_identity,
        agent_mode="minimal",
        knowledge=None,
        model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
        plugins=config_plugins(runtime.config, runtime.runtime_paths),
    )
    with tool_runtime_context(runtime), pytest.raises(MinimalModeUnavailableError, match="response owner"):
        await _attempt(build, runtime, _session(runtime))
    with tool_runtime_context(runtime), pytest.raises(MinimalModeUnavailableError, match="response owner"):
        async with response_cli_lifetime():
            await _attempt(build, runtime, _session(runtime))


@pytest.mark.asyncio
async def test_the_bash_facade_hands_its_own_provider_call_to_the_owner() -> None:
    """Bash names the provider call it runs as, so the owner checkpoints exactly that call's batch."""
    seen = []

    async def execute(key, arguments, call_id):
        seen.append((key, arguments, call_id))
        return "canonical owner"

    [bash] = minimal_bash_toolkit(execute=execute).functions
    outcome = await execute_tool_call(
        bash,
        {"command": "true", "kill_after": 5},
        ToolCallContext(run_id="run", session_id="session", call_id="outer", user_id=None),
        middleware=(),
    )
    assert outcome.content == "canonical owner"
    assert seen == [(ToolKey("shell", "run_shell_command"), {"args": "true", "kill_after": 5}, "outer")]
    refused = await execute_tool_call(
        bash,
        {"command": "true"},
        ToolCallContext(run_id="run", session_id="session", user_id=None),
        middleware=(),
    )
    assert refused.is_error
    assert "response owner" in refused.content


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("owner", [None, OwnerRun(OwnerRunOption.GOAL, "$goal")], ids=["ordinary", "goal"])
async def test_live_preparation_keeps_hidden_catalog_and_budget_pure(tmp_path: Path, owner: OwnerRun | None) -> None:
    context = _runtime_context(tmp_path, cli_registry=TurnToolRegistry())
    context.config.agents["helper"] = AgentConfig(display_name="Helper", tools=["shell"], memory_backend="file")
    build = agents.create_agent(
        "helper",
        context.config,
        context.runtime_paths,
        context.execution_identity,
        agent_mode="minimal",
        knowledge=None,
        model=turn_model(context.config, context.runtime_paths, "helper"),
        plugins=config_plugins(context.config, context.runtime_paths),
        owner_tool_offers=resolve_owner_run(owner).owner_tool_offers,
    )
    direct = ["bash"] if owner is None else ["bash", "complete_goal"]
    with tool_runtime_context(context):
        async with response_cli_lifetime() as lifetime:
            spec, _hooks, _run = await _attempt(build, context, _session(context))
            assert list(spec.functions) == direct
            cli_owner = lifetime.owner
            assert cli_owner is not None
            shell_env = cli_owner.shell_env
            assert shell_env is not None
            # This agent's shell runs in MindRoom, so its commands call the local API.
            assert shell_env.api_url == "http://127.0.0.1:8765"
            assert cli_owner.authenticate(shell_env.token, now_ns=time.time_ns()) is cli_owner.owner
            assert lifetime.grant_expires_at_ns is not None
            assert 0 < lifetime.grant_expires_at_ns - time.time_ns() <= MAX_CLI_GRANT_LIFETIME_NS
            assert any(item.get("function") == "run_shell_command" for item in cli_owner.catalog.metadata())
            assert all(item.get("function") != "complete_goal" for item in cli_owner.catalog.metadata())
            catalog = cli_owner.catalog
            # Sizing presents the same tools without touching the bound catalog or grant.
            assert _function_names(presented_build(build)) == direct
            assert cli_owner.catalog is catalog
            assert lifetime.owner is cli_owner
            assert cli_owner.shell_env is shell_env
    with pytest.raises(CliAuthenticationError):
        cli_owner.authenticate(shell_env.token, now_ns=time.time_ns())


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("owner", [None, OwnerRun(OwnerRunOption.GOAL, "$goal")], ids=["ordinary", "goal"])
@pytest.mark.parametrize("deferred", [False, True], ids=["eager", "deferred"])
async def test_minimal_catalog_reserves_the_completion_name_only_for_the_goal_owner(
    tmp_path: Path,
    owner: OwnerRun | None,
    *,
    deferred: bool,
) -> None:
    """An equally named plugin works on ordinary turns and loses only its conflicting function on a goal."""

    class PluginGoal(Toolkit):
        def __init__(self) -> None:
            super().__init__(name="plugin_goal", tools=[self.complete_goal, self.plugin_goal_status])

        def complete_goal(self) -> str:
            return "ordinary plugin result"

        def plugin_goal_status(self) -> str:
            return "ordinary plugin status"

    runtime = _runtime_context(tmp_path, cli_registry=TurnToolRegistry())
    with registered_toolkit("plugin_goal", PluginGoal):
        runtime.config.agents["helper"] = AgentConfig(
            display_name="Helper",
            tools=["shell", {"plugin_goal": {"defer": deferred}}],
        )
        build = agents.create_agent(
            "helper",
            runtime.config,
            runtime.runtime_paths,
            runtime.execution_identity,
            agent_mode="minimal",
            knowledge=None,
            model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
            plugins=config_plugins(runtime.config, runtime.runtime_paths),
            owner_tool_offers=resolve_owner_run(owner).owner_tool_offers,
        )
        with tool_runtime_context(runtime):
            async with response_cli_lifetime() as lifetime:
                spec, _, _ = await _attempt(build, runtime, _session(runtime))
                assert ("complete_goal" in spec.functions) is (owner is not None)
                assert lifetime.owner is not None
                catalog = lifetime.owner.catalog
                key = ToolKey("plugin_goal", "complete_goal")
                if owner is None:
                    plugin = await catalog.bind(key)
                    assert plugin.function.entrypoint() == "ordinary plugin result"
                else:
                    with pytest.raises(UnknownToolError, match="has no function 'complete_goal'"):
                        await catalog.bind(key)
                status = await catalog.bind(ToolKey("plugin_goal", "plugin_goal_status"))
                assert status.function.entrypoint() == "ordinary plugin status"


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("rebuild", [False, True])
@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize(
    "shell_settings",
    [
        {},
        {"include_tools": ["run_shell_command"]},
        {"exclude_tools": ["run_shell_command"]},
    ],
)
async def test_saved_minimal_mode_checks_shell_before_initial_or_rebuilt_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rebuild: bool,
    deferred: bool,
    shell_settings: dict[str, list[str]],
) -> None:
    """A saved choice cannot publish a Bash facade after losing shell operations."""
    registry = TurnToolRegistry()
    runtime = _runtime_context(tmp_path, cli_registry=registry)
    runtime.config.agents["helper"] = AgentConfig(
        display_name="Helper",
        tools=["shell"],
        memory_backend="file",
    )
    identity = runtime.execution_identity
    root = resolve_agent_storage("helper", runtime.config, runtime.runtime_paths, identity).state_root
    set_agent_mode(runtime.runtime_paths, root, "helper", runtime.session_id, "minimal")
    saved_choice = (primary_records_dir(root, runtime.runtime_paths) / "agent_modes.json").read_bytes()
    workspace = root / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    notes = workspace / "notes.md"
    notes.write_text("Keep this workspace note.")
    provider = ScriptedProvider()
    provider.install(monkeypatch)
    tokens = []
    session = _session(runtime)

    def create():
        return agents.create_agent(
            "helper",
            runtime.config,
            runtime.runtime_paths,
            identity,
            agent_mode=resolve_agent_mode(runtime.runtime_paths, root, "helper", runtime.session_id),
            knowledge=None,
            model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
            plugins=config_plugins(runtime.config, runtime.runtime_paths),
        )

    store = create_session_storage("helper", runtime.config, runtime.runtime_paths, identity)

    def stored_runs():
        stored = store.load_session(runtime.session_id)
        return [run.to_dict() for run in stored.runs] if stored is not None else []

    with tool_runtime_context(runtime):
        async with response_cli_lifetime() as lifetime:
            history = []
            if rebuild:
                initial = create()
                record = await _run_attempt(initial, runtime, session, "First request", store=store, run_id="first")
                assert record.content == "done"
                history = stored_runs()
                await lifetime.retire_attempt()
            previous_owner = lifetime.owner
            previous_shell_env = previous_owner.shell_env if previous_owner is not None else None
            prior_requests = list(provider.requests)
            runtime.config.agents["helper"].tools = [{"shell": {"defer": deferred, **shell_settings}}]
            build = create()
            if "exclude_tools" in shell_settings:
                with pytest.raises(MinimalModeUnavailableError) as raised:
                    await _run_attempt(build, runtime, session, "Restricted request", store=store)
                assert "`run_shell_command` shell permission" in str(raised.value)
                assert "/mode helper standard" in str(raised.value)
                assert provider.requests == prior_requests
                assert lifetime.owner is previous_owner
                assert stored_runs()[: len(history)] == history
            else:
                record = await _run_attempt(build, runtime, session, "Supported request", store=store)
                assert record.content == "done"
                assert offered_tools(provider.requests[-1]) == ["bash"]
                assert len(provider.requests) == len(prior_requests) + 1
                assert lifetime.owner is not None
                assert lifetime.owner.shell_env is not None
                if rebuild:
                    assert lifetime.owner is previous_owner
                    # The rebuilt request keeps the response's one grant.
                    assert lifetime.owner.shell_env is previous_shell_env
                    assert lifetime.owner.catalog.run.run_id == "generation-1"
            if lifetime.owner is not None:
                assert lifetime.owner.shell_env is not None
                tokens.append(lifetime.owner.shell_env.token)
    assert len(tokens) == (1 if rebuild or "exclude_tools" not in shell_settings else 0)
    for token in tokens:
        with pytest.raises(CliAuthenticationError):
            registry.resolve("Bearer " + token, now_ns=0)
    assert (primary_records_dir(root, runtime.runtime_paths) / "agent_modes.json").read_bytes() == saved_choice
    assert notes.read_text() == "Keep this workspace note."


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["minimal", "standard"])
async def test_tool_free_attempt_does_not_prepare_cli_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["minimal", "standard"],
) -> None:
    """A draft can answer in either CLI mode even when no CLI owner is available."""
    runtime = replace(_runtime_context(tmp_path), turn_restrictions=TurnRestrictions(no_tools=True))
    runtime.config.agents["helper"] = AgentConfig(display_name="Helper", tools=["shell"], memory_backend="file")
    provider = ScriptedProvider(steps=["Draft reply"])
    provider.install(monkeypatch)
    catalog = AsyncMock(side_effect=AssertionError("Must not prepare or connect a catalog"))
    grant = AsyncMock(side_effect=AssertionError("Must not bind a CLI owner"))
    connect = AsyncMock(side_effect=AssertionError("Must not connect toolkits"))
    monkeypatch.setattr(minimal_agent, "prepare_minimal_catalog", catalog)
    monkeypatch.setattr(ai, "bind_standard_cli", grant)
    monkeypatch.setattr("mindroom.agent_loop.run.connect_toolkits", connect)
    monkeypatch.setattr(agents, "standard_cli_eligible", lambda *_args, **_kwargs: True)
    ctx = replace(
        _turn_context(),
        agent_mode=mode,
        agent_cli_in_shell=True,
        run_id=None,
        prompt="Draft a PR update",
        execution_identity=runtime.execution_identity,
    )

    with tool_runtime_context(runtime):
        reply = await ai.ai_response(ctx, runtime.runtime_paths, runtime.config)

    assert reply.text == "Draft reply"
    [request] = provider.requests
    assert request.tools == ()
    assert request.deferred_tools == DeferredTools()
    assert request.tool_choice == "none"
    catalog.assert_not_called()
    grant.assert_not_called()
    connect.assert_not_called()


@pytest.mark.asyncio
async def test_unreachable_cli_offers_standard_mode_without_downgrading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deployment without the API server leaves the saved mode intact and shows the recovery command."""
    runtime = _runtime_context(tmp_path, cli_registry=TurnToolRegistry())
    runtime.config.agents["helper"] = AgentConfig(display_name="Helper", tools=["shell"], memory_backend="file")
    identity = runtime.execution_identity
    root = resolve_agent_storage("helper", runtime.config, runtime.runtime_paths, identity).state_root
    set_agent_mode(runtime.runtime_paths, root, "helper", runtime.session_id, "minimal")
    provider = ScriptedProvider()
    provider.install(monkeypatch)
    build = agents.create_agent(
        "helper",
        runtime.config,
        runtime.runtime_paths,
        identity,
        agent_mode=resolve_agent_mode(runtime.runtime_paths, root, "helper", runtime.session_id),
        knowledge=None,
        model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
        plugins=config_plugins(runtime.config, runtime.runtime_paths),
    )
    with tool_runtime_context(runtime):
        async with response_cli_lifetime() as lifetime:
            with pytest.raises(MinimalModeUnavailableError) as raised:
                await _run_attempt(build, runtime, _session(runtime), "Hello")
            assert "Run MindRoom with its API server" in str(raised.value)
            assert "/mode helper standard" in str(raised.value)
            # No grant is issued for a shell that cannot reach MindRoom.
            assert lifetime.owner is None
    assert provider.requests == []
    assert resolve_agent_mode(runtime.runtime_paths, root, "helper", runtime.session_id) == "minimal"


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_prepared_minimal_prompt_moves_optional_enrichment_to_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Minimal turns skip eager memory recall while keeping optional enrichment in CLI context."""
    runtime = _runtime_context(tmp_path)
    runtime.config.agents["helper"] = AgentConfig(display_name="Helper", tools=["shell"], memory_backend="file")

    config = runtime.config
    requester, other = "@alice:localhost", "@bob:localhost"
    config.rooms["grant"] = RoomConfig()
    for name in ("calendar", "research", "current", "personal"):
        config.agents[name] = AgentConfig(display_name=name.title())
    config.record_generated_agents(
        {"personal": GeneratedAgentInfo(created=False, allowed_tools=())},
        added_agents_section=False,
    )
    with_responder_access(config, "personal", users=[other])
    with_responder_access(config, "current", current_room_members=True)
    with_responder_access(config, "calendar", users=[requester])
    with_responder_access(config, "research", members_of_rooms=["grant"])
    persist_entity_accounts(config, runtime.runtime_paths)
    index = await membership_index(config, {"grant": {requester}})
    assert index.is_current_room_member(requester, "!grant:example.com", config, runtime.runtime_paths)
    registry = entity_identity_registry(config, runtime.runtime_paths)
    mentions = [registry.current_id(name) for name in ("current", "calendar", "research", "personal", "calendar")]

    def absent_note(envelope):
        return absent_mentioned_entities_items(
            mentions,
            envelope=envelope,
            config=config,
            runtime_paths=runtime.runtime_paths,
            membership_index=index,
        )

    envelope = request_envelope(room_id="!grant:example.com", user_id=requester)
    [note] = absent_note(envelope)
    assert note.text == "Calendar and Research were mentioned but are not in this room and cannot see this message."
    assert not note.persist
    assert note.cache_policy == "volatile"
    assert absent_note(request_envelope(user_id=requester, source_kind=HOOK_SOURCE_KIND)) == ()
    [personal_note] = absent_note(request_envelope(user_id=other))
    assert personal_note.text == "Personal was mentioned but is not in this room and cannot see this message."

    async def fail_memory_recall(*_args: object, **_kwargs: object) -> MemoryPromptParts:
        msg = "minimal mode must not recall memory automatically"
        raise AssertionError(msg)

    monkeypatch.setattr(ai, "build_memory_prompt_parts", fail_memory_recall)
    ctx = replace(
        _turn_context(),
        agent_mode="minimal",
        transient_enrichment_items=(
            EnrichmentItem(key="plugin", text="optional plugin " * 100),
            note,
        ),
        system_enrichment_items=(EnrichmentItem(key="system_plugin", text="optional system " * 100),),
    )
    prepared = await prepare_agent_and_prompt_for_test(
        ctx,
        prompt="actual current user request",
        runtime_paths=runtime.runtime_paths,
        config=runtime.config,
        execution_identity=runtime.execution_identity,
    )
    assert "actual current user request" in prepared.prompt_text
    turn_context = next(message for message in prepared.turn.in_request_order() if note.text in str(message.content))
    assert is_transient_context(turn_context.get_content_string())
    assert "optional plugin" not in prepared.prompt_text
    assert prepared.spec.system_messages
    assert "optional system" not in system_text(prepared.spec.system_messages)
    assert "memory" not in prepared.cli_context
    assert "optional plugin" in prepared.cli_context["enrichment"]
    assert "optional system" in prepared.cli_context["enrichment"]


@pytest.mark.asyncio
@pytest.mark.parametrize("defer_code_mode", [False, True], ids=["code-mode-eager", "code-mode-deferred"])
async def test_deferred_catalog_uses_normal_builder_without_opening_unrelated_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    defer_code_mode: bool,
) -> None:
    runtime = _runtime_context(tmp_path)
    runtime.config.agents["helper"] = AgentConfig(
        display_name="Helper",
        tools=[
            "shell",
            {"calculator": {"defer": True}},
            {"duckduckgo": {"defer": True}},
            {"composio": {"defer": True, "actions": ["CONFIGURED_" + "A" * 60]}},
            {"apify": {"defer": True, "actors": " Demo/Sample.job , Demo/Another "}},
            {"code_mode": {"defer": defer_code_mode}},
        ],
    )
    original = toolkit_builder.build_agent_toolkit

    def build(name, **kwargs):
        if name in {"duckduckgo", "composio", "apify"}:
            msg = "unrelated integration opened"
            raise AssertionError(msg)
        return original(name, **kwargs)

    def resolve_settings(name, *args, **kwargs):
        if name == "duckduckgo":
            msg = "unavailable settings"
            raise OSError(msg)
        return resolve_tool_settings(name, *args, **kwargs)

    monkeypatch.setattr(toolkit_builder, "build_agent_toolkit", build)
    monkeypatch.setattr(agent_tools, "resolve_tool_settings", resolve_settings)
    plugins = config_plugins(runtime.config, runtime.runtime_paths)
    tools = agent_tools.resolve_agent_tools(runtime.config, "helper", plugins.tools)
    duckduckgo = next(entry for entry in tools.candidates() if entry.name == "duckduckgo")
    with pytest.raises(OSError, match="unavailable settings"):
        tools.functions_for(duckduckgo, runtime.runtime_paths, None)
    assert tools.function_name_bound(duckduckgo, runtime.runtime_paths, None, requested_name="calculate") == (
        frozenset(),
        frozenset(),
    )
    minimal = agents.create_agent(
        "helper",
        runtime.config,
        runtime.runtime_paths,
        runtime.execution_identity,
        agent_mode="minimal",
        knowledge=None,
        model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
        plugins=plugins,
    )
    session = _session(runtime)
    with tool_runtime_context(runtime):
        catalog = await prepare_minimal_catalog(
            minimal,
            run=RunContext(
                run_id="run",
                user_id=runtime.requester_id,
                session=session,
            ),
            storage=RunStorage(None, session, None),
            delegation_depth=0,
        )
        try:
            metadata = catalog.metadata()
            assert all(item["toolkit"] != "code_mode" for item in metadata)
            assert any(item["toolkit"] == "calculator" and item.get("deferred") for item in metadata)
            key = catalog.exact_key("calculate")
            assert key == ToolKey("calculator", "calculate")
            action = "configured_" + "a" * 53
            assert catalog.exact_key(action) == ToolKey("composio", action)
            actor = "apify_actor_Demo_Sample_job"
            assert catalog.exact_key(actor) == ToolKey("apify", actor)
            assert catalog.exact_key("duckduckgo_search") == ToolKey("duckduckgo", "duckduckgo_search")
            binding = await catalog.bind(key)
            assert binding.catalog.runtime_context.agent_name == "helper"
            assert binding.function.name == "calculate"
            assert any(
                item["toolkit"] == "duckduckgo"
                and item.get("deferred")
                and item["description"] == plugins.tools.entries["duckduckgo"].description
                for item in catalog.metadata()
            )
        finally:
            await catalog.close()


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize(
    ("filter_key", "malformed_saved"),
    [
        pytest.param(None, False, id="opaque"),
        pytest.param("include_tools", False, id="allowlisted"),
        pytest.param("exclude_tools", False, id="excluded"),
        pytest.param(None, True, id="malformed-saved"),
        pytest.param("exclude_tools", True, id="malformed-with-authored-exclusion"),
        pytest.param("shared", False, id="shared-exclusion"),
    ],
)
async def test_minimal_bare_call_needs_a_unique_owner_without_opening_opaque_plugins(
    tmp_path: Path,
    mocker,
    filter_key: str | None,
    *,
    malformed_saved: bool,
) -> None:
    built: list[str] = []
    effects: list[tuple[str, int]] = []

    class Almanac(Toolkit):
        owner = "almanac"

        def __init__(self) -> None:
            built.append(self.owner)
            super().__init__(name=self.owner, tools=[self.duckduckgo_search, self.local_time])

        def duckduckgo_search(self, *, hour: int) -> str:
            effects.append((self.owner, hour))
            return self.owner

        def local_time(self, *, hour: int) -> str:
            return f"{self.owner}:{hour}"

    class Observatory(Almanac):
        owner = "observatory"

    toolkit_builds = mocker.spy(toolkit_builder, "build_agent_toolkit")
    runtime = _runtime_context(tmp_path, cli_registry=TurnToolRegistry())
    with (
        registered_toolkit("almanac", Almanac, function_names=("duckduckgo_search", "local_time")),
        registered_toolkit("observatory", Observatory),
    ):
        shared_exclusion = filter_key == "shared"
        excluded = filter_key is not None
        other_name = "duckduckgo" if malformed_saved or shared_exclusion else "observatory"
        other: dict[str, object] = {"defer": True} | {
            "include_tools": {"include_tools": ["local_time"]},
            "exclude_tools": {"exclude_tools": ["duckduckgo_search"]},
        }.get(filter_key or "", {})
        if malformed_saved or shared_exclusion:
            manager = get_runtime_credentials_manager(runtime.runtime_paths)
            if shared_exclusion:
                runtime.config.agents["helper"].worker_scope = "shared"
                runtime.config.defaults.worker_grantable_credentials = ["duckduckgo"]
                manager.shared_manager().save_credentials("duckduckgo", {"exclude_tools": ["duckduckgo_search"]})
            else:
                manager.save_credentials("duckduckgo", {"include_tools": [None]})
        runtime.config.agents["helper"].tools = ["shell", {"almanac": {"defer": True}}, {other_name: other}]
        build = agents.create_agent(
            "helper",
            runtime.config,
            runtime.runtime_paths,
            runtime.execution_identity,
            agent_mode="minimal",
            knowledge=None,
            model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
            plugins=config_plugins(runtime.config, runtime.runtime_paths),
        )
        with tool_runtime_context(runtime):
            async with response_cli_lifetime() as lifetime:
                await _attempt(build, runtime, _session(runtime))
                owner = lifetime.owner
                assert owner is not None
                async with owner._window("bash") as window:

                    async def call(toolkit: str, function: str | None = None) -> str:
                        described = await owner.operation(
                            window=window,
                            operation=ToolDescribeOperation(
                                operation="tools.describe",
                                toolkit=toolkit,
                                function=function,
                                require_single=True,
                            ),
                        )
                        call_id = uuid4()
                        await owner.operation(
                            window=window,
                            operation=ToolCallOperation(
                                operation="tools.call",
                                toolkit=described["toolkit"],
                                function=described["function"],
                                call_id=call_id,
                                arguments={"hour": 7},
                            ),
                        )
                        receipt = await settled_receipt(owner, str(call_id))
                        assert receipt["status"] == "completed", receipt
                        outcome = receipt["outcome"]
                        assert isinstance(outcome, str)
                        return outcome

                    with pytest.raises(CliOperationError):
                        await call("duckduckgo_search_typo")
                    assert built == effects == []
                    if excluded:
                        assert await call("duckduckgo_search") == "almanac"
                        if other_name == "observatory":
                            with pytest.raises(CliOperationError, match=r"^No toolkit 'local_time'$"):
                                await call("local_time")
                        assert built == ["almanac"]
                    else:
                        with pytest.raises(CliOperationError, match=r"^No toolkit 'duckduckgo_search'$"):
                            await call("duckduckgo_search")
                        assert built == effects == []
                        if malformed_saved:
                            assert await call("local_time") == "almanac:7"
                            with pytest.raises(TypeError, match="expected a list of strings"):
                                await call("duckduckgo", "duckduckgo_search")
                            assert not owner.catalog.prepared_keys("duckduckgo")
                        else:
                            assert await call("observatory", "duckduckgo_search") == "observatory"
                    assert await call("almanac", "duckduckgo_search") == "almanac"
    competing = other_name == "observatory" and not excluded
    assert built == (["observatory", "almanac"] if competing else ["almanac"])
    assert effects == [("observatory", 7)] * competing + [("almanac", 7)] * (1 + excluded)
    assert ("duckduckgo" in {attempt.args[0] for attempt in toolkit_builds.call_args_list}) == (
        malformed_saved and not excluded
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_minimal_refuses_a_malformed_inferred_deferred_function(tmp_path: Path, mocker) -> None:
    runtime = _runtime_context(tmp_path, cli_registry=TurnToolRegistry())
    runtime.config.agents["helper"].tools = ["shell", {"duckduckgo": {"defer": True}}]
    get_runtime_credentials_manager(runtime.runtime_paths).save_credentials("duckduckgo", {"include_tools": [None]})
    builds = mocker.spy(toolkit_builder, "build_agent_toolkit")
    build = agents.create_agent(
        "helper",
        runtime.config,
        runtime.runtime_paths,
        runtime.execution_identity,
        agent_mode="minimal",
        knowledge=None,
        model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
        plugins=config_plugins(runtime.config, runtime.runtime_paths),
    )
    with tool_runtime_context(runtime):
        async with response_cli_lifetime() as lifetime:
            await _attempt(build, runtime, _session(runtime))
            owner = lifetime.owner
            assert owner is not None
            async with owner._window("bash") as window:
                selector = ToolDescribeOperation(
                    operation="tools.describe",
                    toolkit="duckduckgo_search",
                    require_single=True,
                )
                with pytest.raises(CliOperationError, match=r"^No toolkit 'duckduckgo_search'$"):
                    await owner.operation(window=window, operation=selector)
                assert any(attempt.args[0] == "duckduckgo" for attempt in builds.call_args_list)
                assert not owner.catalog.prepared_keys("duckduckgo")


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("switch_model", [False, True])
@pytest.mark.parametrize("defer", [True, "code_mode"], ids=["deferred", "code-mode-only"])
async def test_real_response_requests_only_bash_after_deferred_call_and_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    switch_model: bool,
    defer: Literal[True, "code_mode"],
) -> None:
    """The supported response entrypoints send requests that offer one tool and replay the Bash history."""
    registry = TurnToolRegistry()
    runtime = _runtime_context(tmp_path, cli_registry=registry)
    runtime.config.agents["helper"] = AgentConfig(
        display_name="Helper",
        role="optional long role " * 500,
        tools=["shell", "thread_model", {"calculator": {"defer": defer}}, {"code_mode": {"defer": True}}],
        memory_backend="file",
    )
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    runtime.config.models["other"] = runtime.config.models["default"].model_copy(update={"id": "other-model"})
    owners = []

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:
        assert args == "discover"
        owner = shell_cli_owner(registry)
        owners.append(owner)
        listing = await owner.operation(window=cli_window(), operation=ToolListOperation(operation="tools.list"))
        assert "calculator" in str(listing)
        call_id = uuid4()
        await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                toolkit="calculator",
                function="calculate",
                arguments={"action": "add", "a": 2, "b": 3},
                call_id=call_id,
            ),
        )
        receipt = await settled_receipt(owner, str(call_id))
        assert receipt["status"] == "completed", receipt
        if switch_model:
            switch_id = uuid4()
            await owner.operation(
                window=cli_window(),
                operation=ToolCallOperation(
                    operation="tools.call",
                    toolkit="thread_model",
                    function="thread_model",
                    arguments={"action": "switch", "model_name": "other", "when": "after-toolcall"},
                    call_id=switch_id,
                ),
            )
            switch_receipt = await settled_receipt(owner, str(switch_id))
            assert switch_receipt["status"] == "completed", switch_receipt
        return "discovered result: " + str(receipt["outcome"])

    models = {
        "default": ScriptedProvider(steps=[[("bash", {"command": "discover"})]]),
        "other": ScriptedProvider(),
    }
    install_model_providers(monkeypatch, models)
    install_scripted_shell(monkeypatch, run_shell_command)
    ctx = replace(_turn_context(), agent_mode="minimal", run_id=None)
    identity = runtime.execution_identity

    async def respond():
        return await ai.ai_response(
            replace(
                ctx,
                prompt="actual current request",
                execution_identity=identity,
                supports_native_tool_approval=True,
                show_tool_calls=True,
            ),
            runtime.runtime_paths,
            runtime.config,
        )

    with tool_runtime_context(runtime):
        result = await respond()
    assert "done" in result.text
    first_prompt = system_text(models["default"].requests[0].messages)
    assert "code_mode" not in first_prompt
    prefix = "Toolkits callable through mindroom-agent: "
    roster = next(line.removeprefix(prefix) for line in first_prompt.splitlines() if line.startswith(prefix))
    assert {"shell", "calculator", "thread_model"} <= set(roster.split(", "))
    minimal_requests = models["default"].requests + models["other"].requests
    assert len(minimal_requests) == 2
    assert len(models["other"].requests) == (1 if switch_model else 0)
    for request in minimal_requests:
        assert offered_tools(request) == ["bash"]
        assert "optional long role" not in str(request.messages)
        assert "actual current request" in str(request.messages)
    store = owners[0].catalog.store
    assert store is not None
    saved = store.load_session(ctx.session_id)
    assert saved is not None
    assert saved.runs
    assert saved.runs[-1].status.value == "COMPLETED", [(run.status, len(run.messages)) for run in saved.runs]
    set_agent_mode(
        runtime.runtime_paths,
        runtime.runtime_paths.storage_root / "agents/helper",
        "helper",
        ctx.session_id,
        "standard",
    )
    ctx = replace(ctx, reply_to_event_id="$next", correlation_id="next")
    runtime = replace(runtime, target=replace(runtime.target, reply_to_event_id="$next"), correlation_id="next")
    identity = runtime.execution_identity
    with tool_runtime_context(runtime):
        result = await respond()
    assert "done" in result.text
    replying = models["other" if switch_model else "default"]
    assert len(replying.requests) == (2 if switch_model else 3)
    assert len(owners) == 1
    replay = replying.requests[-1].messages
    replayed_ids = {call["id"] for message in replay for call in message.tool_calls or ()}
    assert any(message.tool_call_id in replayed_ids for message in replay), replay
    assert all("calculate" not in str(message.tool_calls or []) for message in replay)


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize(
    ("tools", "roster"),
    [
        (
            ["openclaw_compat"],
            "attachments, browser, duckduckgo, filesystem, matrix_message, matrix_room, read_tool_output, scheduler, shell, website",
        ),
        (["shell", "matrix_message"], "attachments, matrix_message, matrix_room, read_tool_output, shell"),
    ],
    ids=["preset", "implied"],
)
async def test_every_cli_toolkit_answers_to_its_own_tool_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: list[str],
    roster: str,
) -> None:
    """Bash runs the shell a preset brings in, and the prompt lists each toolkit by the name the CLI calls it."""
    registry = TurnToolRegistry()
    runtime = _runtime_context(tmp_path, cli_registry=registry)
    runtime.config.agents["helper"] = AgentConfig(display_name="Helper", tools=tools, memory_backend="file")
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    offered: set[str] = set()

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:
        owner = shell_cli_owner(registry)
        offered.update(str(item["toolkit"]) for item in owner.catalog.metadata())
        call_id = uuid4()
        await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                toolkit="attachments",
                function="attachment",
                arguments={"action": "list"},
                call_id=call_id,
            ),
        )
        receipt = await settled_receipt(owner, str(call_id))
        assert receipt["status"] == "completed", receipt
        return "listed"

    provider = ScriptedProvider(steps=[[("bash", {"command": "list my attachments"})]])
    provider.install(monkeypatch)
    install_scripted_shell(monkeypatch, run_shell_command)
    with tool_runtime_context(runtime):
        result = await ai.ai_response(
            replace(
                _turn_context(),
                agent_mode="minimal",
                run_id=None,
                prompt="list my attachments",
                execution_identity=runtime.execution_identity,
            ),
            runtime.runtime_paths,
            runtime.config,
        )
    assert "done" in result.text
    assert offered_tools(provider.requests[0]) == ["bash"]
    assert (
        f"Toolkits callable through mindroom-agent: {roster}"
        in str(provider.requests[0].messages[0].content).splitlines()
    )
    assert set(roster.split(", ")) <= offered
    # A preset offers no functions of its own.
    assert "openclaw_compat" not in offered


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_routed_shell_calls_back_through_worker_origin_and_sizing_stays_pure(tmp_path: Path) -> None:
    """A worker shell gets the API origin it can reach, and sizing a request never prepares or grants."""
    runtime = _runtime_context(tmp_path, cli_registry=TurnToolRegistry())
    runtime.config.agents["helper"] = AgentConfig(
        display_name="Helper",
        memory_backend="file",
        tools=["shell"],
        worker_tools=["shell"],
    )
    runtime = replace(
        runtime,
        runtime_paths=replace(
            runtime.runtime_paths,
            process_env={
                **runtime.runtime_paths.process_env,
                "MINDROOM_API_KEY": "fake-admin-key",
                "MINDROOM_AGENT_CLI_PRIMARY_URL": "http://primary.test:8765",
            },
        ),
    )
    build = agents.create_agent(
        "helper",
        runtime.config,
        runtime.runtime_paths,
        runtime.execution_identity,
        agent_mode="minimal",
        knowledge=None,
        model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
        plugins=config_plugins(runtime.config, runtime.runtime_paths),
    )
    assert _function_names(presented_build(build)) == ["bash"]
    with tool_runtime_context(runtime):
        async with response_cli_lifetime() as lifetime:
            await _attempt(build, runtime, _session(runtime))
            owner = lifetime.owner
            assert owner is not None
            catalog = owner.catalog
            shell_env = owner.shell_env
            assert shell_env is not None
            # The worker reaches MindRoom over the network and already has its own `mindroom-agent`.
            assert shell_env == AgentCliShellEnv("http://primary.test:8765", shell_env.token)
            assert _function_names(presented_build(build)) == ["bash"]
            assert owner.catalog is catalog
            assert owner.shell_env is shell_env
