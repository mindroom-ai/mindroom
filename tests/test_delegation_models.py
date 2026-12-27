"""Subagent model overrides select a configured model without changing identity."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.ai import run_delegated_child_response
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig, ModelPricing, ReasoningConfig
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.custom_tools.workflow import WorkflowTools
from mindroom.delegation.sessions import load_subagent
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.model_defaults import CODEX_GPT_ALIAS, CODEX_GPT_ENDPOINT
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.thread_models import resolve_thread_model_override, set_thread_model_override
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_system.events import format_tool_combined, serialize_tool_trace
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.agent_tool_helpers import toolkit_offers
from tests.delegation_helpers import (
    ScriptedAgents,
    _delegate_runtime_context,
    _runtime_paths,
    default_delegation_executor,
    direct_failure_text,
    inline_delegation_config,
    respond,
    subagent_id_from_result,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.minimal_agent_fixtures import agent_cli_api  # noqa: F401 - agent_cli_api is a pytest fixture
from tests.room_settings_helpers import set_room_model_override
from tests.test_delegation_direct_audit import _identity
from tests.tool_job_helpers import DelegatingLeader, answer_of, tool_job_runtime

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelProvider
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


@pytest.fixture
def restricted_config() -> Config:
    """A leader that delegates its work to a different model than it uses itself."""
    return inline_delegation_config(
        {
            "leader": AgentConfig(
                display_name="Leader",
                delegate_to=["leader", "worker"],
                default_subagent_model="fast",
                allowed_subagent_models=["fast"],
            ),
            "worker": AgentConfig(display_name="Worker"),
        },
        models={
            "default": ModelConfig(
                provider="openai",
                id="lead",
                reasoning=ReasoningConfig(levels=["high"], default="high"),
            ),
            "fast": ModelConfig(
                provider="openai",
                id="fast",
                reasoning=ReasoningConfig(levels=["high"], default="high"),
            ),
            "plain": ModelConfig(provider="openai", id="plain"),
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("authored_price", [None, ModelPricing(input=1, output=2)], ids=["inherited", "conflicting"])
async def test_allowed_model_catalogs(
    tmp_path: Path,
    restricted_config: Config,
    authored_price: ModelPricing | None,
) -> None:
    """Show only allowed aliases, but use the ID and price their provider requests actually get."""
    caller = restricted_config.agents["leader"]
    caller.allowed_subagent_models, caller.default_subagent_model = ["plain"], "plain"
    restricted_config.models["plain"] = ModelConfig(
        provider="codex",
        id=f"openai-codex/{CODEX_GPT_ALIAS}",
        pricing=authored_price,
    )
    restricted_config.models["private-codex"] = ModelConfig(
        provider="codex",
        id=CODEX_GPT_ENDPOINT,
        pricing=ModelPricing(input=2, output=8, cache_read=0.2),
    )
    delegate = DelegateTools("leader", _runtime_paths(tmp_path), restricted_config, tmp_path)
    workflow = WorkflowTools(restricted_config, "leader")
    run = toolkit_offers(delegate, "run_subagent").parameters["properties"]["model"]["description"]
    write = toolkit_offers(workflow, "workflow_write").parameters["properties"]["source"]["description"]
    help_text = await workflow.workflow_read(action="help")
    choice = (
        f"plain ({CODEX_GPT_ENDPOINT}) [self-copy default]: unknown ctx, 2/8/0.2/2 "
        "(rates in USD/1M tokens: input/output/cache-read/cache-write)."
    )
    assert f"Available models: {choice}" in run
    assert f"Available models: {choice}" in write
    assert f"\nModels: {choice}\n" in help_text
    for text in (run, write, help_text):
        assert all(
            leak not in text for leak in ("default (lead)", "default[", "fast[", "append @<level>", "private-codex")
        )


@pytest.mark.asyncio
async def test_self_copy_catalogs_mark_the_scoped_default(tmp_path: Path, restricted_config: Config) -> None:
    """The room and resolved thread choose the default unless a self-copy default is configured."""
    config, paths, identity = restricted_config, _runtime_paths(tmp_path), replace(_identity(), thread_id=None)
    caller = config.agents["leader"]
    caller.default_subagent_model = None
    caller.allowed_subagent_models = ["default", "fast", "plain"]
    delegate = DelegateTools("leader", paths, config, tmp_path, execution_identity=identity)
    workflow = WorkflowTools(config, "leader", identity.room_id, paths)

    async def assert_default(choice: str | None, selected: str = "") -> None:
        run = toolkit_offers(delegate, "run_subagent").parameters["properties"]["model"]["description"]
        write = toolkit_offers(workflow, "workflow_write").parameters["properties"]["source"]["description"]
        help_text = await workflow.workflow_read(action="help")
        marker = f" [self-copy default{selected}]"
        for text in (run, write, help_text):
            if choice is None:
                assert " [self-copy default" not in text
                assert "fast[" not in text
            else:
                assert text.count(marker) == 1
                assert f"{choice}{marker}" in text

    set_room_model_override(paths, room_id="!room:example.org", model_name="plain")
    await assert_default("plain")
    set_thread_model_override(
        paths,
        thread_id="$thread",
        model_name="fast@high",
        entity_names=("leader",),
        config=config,
    )
    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
        await assert_default("fast[*high]")
        config.models["fast"].reasoning = ReasoningConfig(levels=["low", "high"], default="low")
        await assert_default("fast[*low|high]", ": fast@high")
        caller.allowed_subagent_models = ["default", "plain"]
        await assert_default(None)
        caller.default_subagent_model = "default"
        await assert_default("default[*high] (lead)")


@pytest.mark.asyncio
async def test_delegate_checks_explicit_profile_and_inherited_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restricted_config: Config,
) -> None:
    """Check the complete choice, but never expose reasoning levels for excluded aliases."""
    config, paths, identity = restricted_config, _runtime_paths(tmp_path), _identity()
    entity_ids(config, paths)
    child = ScriptedModel([answer("From fast")] * 4)
    providers = ScriptedAgents({"worker": child})
    providers.install(monkeypatch)
    tools = DelegateTools(
        "leader",
        paths,
        config,
        tmp_path,
        identity,
        delegation_executor=default_delegation_executor(),
    )
    profiles = tmp_path / "subagents"
    profiles.mkdir()
    (profiles / "critic.md").write_text("---\ndescription: Review a draft\nmodel: default\n---\nReview it.")
    denied = "Cannot delegate: model is not allowed."
    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
        for model in ("default", "default@high", "default@low", "missing", "missing@high"):
            refusal = direct_failure_text(await tools.run_subagent("Review", model=model))
            assert refusal == denied
        assert direct_failure_text(await tools.run_subagent("Review", profile="critic")) == denied
        assert "unsupported level 'low' for fast; supported: high" in direct_failure_text(
            await tools.run_subagent("Review", model="fast@low"),
        )
        config.agents["worker"].model = "default@high"
        assert direct_failure_text(await tools.run_subagent("Review", agent_name="worker")) == denied
        assert "From fast" in str(await tools.run_subagent("Review", agent_name="worker", model="fast@high"))
        config.agents["worker"].model = "fast"
        assert "From fast" in str(await tools.run_subagent("Review", agent_name="worker"))
        set_room_model_override(paths, room_id="!room:example.org", model_name="default")
        assert direct_failure_text(await tools.run_subagent("Review", agent_name="worker")) == denied
        set_room_model_override(paths, room_id="!room:example.org", model_name="fast@high")
        assert "From fast" in str(await tools.run_subagent("Review", agent_name="worker"))
        set_thread_model_override(
            paths,
            thread_id="$thread",
            model_name="default",
            entity_names=("worker",),
            config=config,
        )
        assert direct_failure_text(await tools.run_subagent("Review", agent_name="worker")) == denied
        set_thread_model_override(
            paths,
            thread_id="$thread",
            model_name="fast@high",
            entity_names=("worker",),
            config=config,
        )
        assert "From fast" in str(await tools.run_subagent("Review", agent_name="worker"))
    assert providers.built_models == ["fast@high", "fast", "fast@high", "fast@high"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("when", "allowed_ref", "caller_removed"),
    [("after-toolcall", "fast@high", False), ("next-turn", "fast", False), ("next-turn", "fast", True)],
)
async def test_running_child_can_switch_only_to_allowed_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restricted_config: Config,
    when: str,
    allowed_ref: str,
    caller_removed: bool,
) -> None:
    """The live caller's allowlist governs the child's catalog and thread writes, not just admission."""
    config, paths, identity = restricted_config, _runtime_paths(tmp_path), _identity()
    config.agents["leader"].allowed_subagent_models = (
        ["fast", "plain"] if caller_removed else ["default", "fast", "plain"]
    )
    config.agents["worker"].tools = ["thread_model"]
    live = config
    entity_ids(config, paths)
    context = replace(
        _delegate_runtime_context(config, paths, execution_identity=identity),
        config_provider=lambda: live,
    )

    async def reload() -> None:
        nonlocal live
        live = config.model_copy(deep=True)
        if caller_removed:
            del live.agents["leader"]
        else:
            live.agents["leader"].allowed_subagent_models = ["fast", "plain"]

    async def check_no_override() -> None:
        assert not resolve_thread_model_override(paths, "$thread", config=config).active

    child = ScriptedModel(
        [
            [
                Await(reload),
                *calls(
                    tool_call("thread_model", "list", action="list"),
                    tool_call("thread_model", "get", action="get"),
                    tool_call("thread_model", "denied", action="switch", model_name="default@high", when=when),
                    tool_call("thread_model", "unknown", action="switch", model_name="missing@high", when=when),
                    tool_call("thread_model", "bad-level", action="switch", model_name="fast@low", when=when),
                ),
            ],
            [
                Await(check_no_override),
                *calls(tool_call("thread_model", "allowed", action="switch", model_name=allowed_ref, when=when)),
            ],
            answer("Switched"),
        ],
    )
    providers = ScriptedAgents({"worker": child})
    providers.install(monkeypatch)
    tools = DelegateTools(
        "leader",
        paths,
        config,
        tmp_path,
        identity,
        delegation_executor=default_delegation_executor(),
    )
    with tool_runtime_context(context):
        assert "Switched" in str(await tools.run_subagent("Report", agent_name="worker", model="plain"))

    payloads = {
        message.tool_call_id: json.loads(message.content)
        for message in child.requests[1].messages
        if message.tool_call_id is not None and isinstance(message.content, str)
    }
    assert [model["name"] for model in payloads["list"]["models"]] == ["fast", "plain"]
    assert payloads["get"]["available_models"] == ["fast", "plain"]
    assert (
        payloads["denied"]
        == payloads["unknown"]
        == {
            "tool": "thread_model",
            "status": "error",
            "action": "switch",
            "message": "Model is not allowed.",
        }
    )
    assert "unsupported level 'low' for fast; supported: high" in payloads["bad-level"]["message"]
    assert resolve_thread_model_override(paths, "$thread", config=config).active["worker"] == allowed_ref
    assert providers.built_models == (["plain", allowed_ref] if when == "after-toolcall" else ["plain"])


@pytest.mark.asyncio
async def test_denied_delegation_trace_does_not_expose_the_target_fence(tmp_path: Path) -> None:
    """An implicit model refusal names neither the child nor the aliases it can use."""
    config = inline_delegation_config(
        {
            "leader": AgentConfig(display_name="Leader", delegate_to=["private_worker"]),
            "private_worker": AgentConfig(
                display_name="Worker",
                model="private_model",
                allowed_models=["private_model"],
            ),
        },
        models={name: ModelConfig(provider="openai", id=name) for name in ("default", "private_model")},
    )
    paths, identity = _runtime_paths(tmp_path), _identity()
    assert identity.room_id is not None
    set_room_model_override(paths, room_id=identity.room_id, model_name="default")
    tools = DelegateTools(
        "leader",
        paths,
        config,
        tmp_path,
        identity,
        delegation_executor=default_delegation_executor(),
    )
    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
        refusal = direct_failure_text(await tools.run_subagent("Report", agent_name="private_worker"))

    # The requested target is already in the tool arguments; the refusal must not reveal it or its fence.
    _, trace = format_tool_combined("run_subagent", {"task": "Report"}, refusal, is_error=True)
    [event] = serialize_tool_trace([trace])
    assert event["result_preview"] == "Model `default` is not allowed."


@pytest.mark.asyncio
async def test_a_child_of_a_resumed_team_reply_continues_on_the_model_it_switched_to(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restricted_config: Config,
) -> None:
    """Only the resumed team reply itself is held to its models; the child's own turn can still continue."""
    config, paths, identity = restricted_config, _runtime_paths(tmp_path), _identity()
    config.agents["leader"].allowed_subagent_models = ["fast", "plain"]
    config.agents["worker"].tools = ["thread_model"]
    entity_ids(config, paths)
    context = replace(
        _delegate_runtime_context(config, paths, execution_identity=identity),
        _resumed_team_reply=True,
    )
    switch = tool_call("thread_model", "switch", action="switch", model_name="fast", when="after-toolcall")
    providers = ScriptedAgents({"worker": ScriptedModel([calls(switch), answer("Switched")])})
    providers.install(monkeypatch)
    tools = DelegateTools(
        "leader",
        paths,
        config,
        tmp_path,
        identity,
        delegation_executor=default_delegation_executor(),
    )
    with tool_runtime_context(context):
        assert "Switched" in str(await tools.run_subagent("Report", agent_name="worker", model="plain"))
    assert providers.built_models == ["plain", "fast"]


@pytest.mark.asyncio
async def test_inline_delegation_prepares_inherited_model_with_live_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restricted_config: Config,
) -> None:
    """An inline child selects its inherited model from the live config."""
    config, paths = restricted_config, _runtime_paths(tmp_path)
    config.agents["worker"].model = "default@high"
    child = ScriptedModel([answer("From fast")])
    providers = ScriptedAgents({"worker": child, "leader": ScriptedModel([])})
    providers.install(monkeypatch)
    live = config
    context = replace(
        _delegate_runtime_context(config, paths, execution_identity=_identity()),
        config_provider=lambda: live,
    )
    leader = DelegatingLeader(config, paths, context.execution_identity, providers)
    with tool_runtime_context(context):

        async def reload() -> None:
            nonlocal live
            live = config.model_copy(deep=True)
            live.agents["worker"].model = "fast"

        run = await leader.reply(
            [Await(reload), *calls(tool_call("run_subagent", "report", task="Report", agent_name="worker"))],
            answer("Done"),
        )
    assert "From fast" in str(answer_of(run, "report").content)
    assert providers.built_models[-1] == "fast"
    assert len(child.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("through_loop", [False, True], ids=["direct-tool", "inline-turn"])
async def test_follow_up_reauthorizes_the_saved_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restricted_config: Config,
    *,
    through_loop: bool,
) -> None:
    """Neither a follow-up nor a prepared child can run a saved model after the caller's policy changes."""
    config, paths, identity = restricted_config, _runtime_paths(tmp_path), _identity()
    entity_ids(config, paths)
    child_model = ScriptedModel([answer("First"), answer("Follow-up")])
    providers = ScriptedAgents({"worker": child_model, "leader": ScriptedModel([])})
    providers.install(monkeypatch)
    live = config
    context = replace(
        _delegate_runtime_context(config, paths, execution_identity=identity),
        config_provider=lambda: live,
    )
    owner = context.execution_identity
    leader = DelegatingLeader(config, paths, owner, providers)
    tools = DelegateTools(
        "leader",
        paths,
        config,
        tmp_path,
        owner,
        delegation_executor=default_delegation_executor(),
    )

    async def follow(subagent_id: str, turn: str) -> str:
        if not through_loop:
            result = await tools.continue_subagent(subagent_id, "Next")
            return direct_failure_text(result) if isinstance(result, ToolOutcome) else str(result)
        call = tool_call("continue_subagent", turn, subagent_id=subagent_id, message="Next")
        run = await leader.reply(calls(call), answer("Done"), run_id=turn)
        return str(answer_of(run, turn).content)

    with tool_runtime_context(context):
        first = await tools.run_subagent("Report", agent_name="worker", model="fast@high")
        subagent_id = subagent_id_from_result(first)
        assert "Follow-up" in await follow(subagent_id, "allowed")
        live = config.model_copy(deep=True)
        live.agents["leader"].default_subagent_model, live.agents["leader"].allowed_subagent_models = "plain", ["plain"]
        live.agents["worker"].model = "plain"
        refusal = "Cannot delegate: model is not allowed."
        result = await follow(subagent_id, "denied")
        assert refusal in result
        assert "fast" not in result
        assert "@high" not in result
        if not through_loop:
            child = await load_subagent(subagent_id, owner=owner, config=config, runtime_paths=paths, depth=0)
            assert (
                await run_delegated_child_response(
                    child,
                    prompt="Next",
                    config=config,
                    runtime_paths=paths,
                    refresh_scheduler=None,
                )
                == refusal
            )
    assert len(child_model.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("through_loop", [False, True], ids=["direct-tool", "inline-turn"])
async def test_follow_up_model_override_replaces_the_saved_choice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restricted_config: Config,
    through_loop: bool,
) -> None:
    """The new choice needs its own permission and becomes the default for this child only."""
    config, paths, owner = restricted_config, _runtime_paths(tmp_path), _identity()
    config.models["plain"] = ModelConfig(provider="anthropic", id="test-alternate")
    set_thread_model_override(
        paths,
        thread_id="$thread",
        model_name="default@high",
        entity_names=("worker",),
        config=config,
    )
    child_model = ScriptedModel([answer("First"), answer("Switched"), answer("Still switched")])
    providers = ScriptedAgents({"worker": child_model, "leader": ScriptedModel([])})
    providers.install(monkeypatch)
    context = _delegate_runtime_context(config, paths, execution_identity=owner)
    owner = context.execution_identity
    leader = DelegatingLeader(config, paths, owner, providers)
    tools = DelegateTools("leader", paths, config, tmp_path, owner, delegation_executor=default_delegation_executor())

    async def follow(turn: str, *, model: str | None = None) -> str:
        if through_loop:
            call = tool_call("continue_subagent", turn, subagent_id=subagent_id, message=turn, model=model)
            run = await leader.reply(calls(call), answer("Done"), run_id=turn)
            return str(answer_of(run, turn).content)
        result = await tools.continue_subagent(subagent_id, turn, model=model)
        return direct_failure_text(result) if isinstance(result, ToolOutcome) else str(result)

    with tool_runtime_context(context):
        first = await tools.run_subagent("Report", agent_name="worker", model="fast@high")
        subagent_id = subagent_id_from_result(first)
        original = await load_subagent(subagent_id, owner=owner, config=config, runtime_paths=paths, depth=0)
        assert "model is not allowed" in await follow("denied", model="plain")
        assert len(child_model.requests) == 1
        config.agents["leader"].allowed_subagent_models = ["fast", "plain"]
        assert "Switched" in await follow("switch", model="plain")
        assert "Still switched" in await follow("keep")
        child = await load_subagent(subagent_id, owner=owner, config=config, runtime_paths=paths, depth=0)
    assert (child.session_id, child.requested_model_name) == (original.session_id, "plain")
    assert resolve_thread_model_override(paths, "$thread", config=config).active == {"worker": "default@high"}
    assert [ref for ref in providers.built_models if ref != "default"] == ["fast@high", "plain", "plain"]
    assert [m.content for m in child_model.requests[-1].messages if m.role == "assistant"] == ["First", "Switched"]


@pytest.mark.asyncio
async def test_follow_up_does_not_disclose_a_removed_reasoning_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restricted_config: Config,
) -> None:
    """Only explicit choices receive level diagnostics; a saved reference is not a new choice."""
    config, paths, identity = restricted_config, _runtime_paths(tmp_path), _identity()
    entity_ids(config, paths)
    model = ScriptedModel([answer("First")])
    ScriptedAgents({"worker": model}).install(monkeypatch)
    live = config
    context = replace(
        _delegate_runtime_context(config, paths, execution_identity=identity),
        config_provider=lambda: live,
    )
    tools = DelegateTools(
        "leader",
        paths,
        config,
        tmp_path,
        context.execution_identity,
        delegation_executor=default_delegation_executor(),
    )
    with tool_runtime_context(context):
        result = await tools.run_subagent("Report", agent_name="worker", model="fast@high")
        assert "First" in str(result)
        subagent_id = subagent_id_from_result(result)
        live = config.model_copy(deep=True)
        live.models["fast"].reasoning = ReasoningConfig(levels=["low"], default="low")
        assert direct_failure_text(await tools.continue_subagent(subagent_id, "Next")) == (
            "Cannot delegate: model is not allowed."
        )
        assert direct_failure_text(await tools.run_subagent("Report", agent_name="worker", model="fast@bogus")) == (
            "Cannot delegate: unsupported level 'bogus' for fast; supported: low."
        )
    assert len(model.requests) == 1


def test_tool_schemas_only_add_the_self_copy_note_when_configured(tmp_path: Path) -> None:
    """Only tools that can start self-copies describe the configured default."""
    config = Config(
        agents={
            "leader": AgentConfig(display_name="Leader", delegate_to=["leader"]),
            "worker": AgentConfig(display_name="Worker"),
        },
        models={"default": ModelConfig(provider="openai", id="worker")},
    )
    paths = _runtime_paths(tmp_path)

    def descriptions() -> tuple[str, str]:
        delegate = toolkit_offers(DelegateTools("leader", paths, config, tmp_path), "run_subagent")
        workflow = toolkit_offers(WorkflowTools(config, "leader"), "workflow_write")
        return (
            delegate.parameters["properties"]["model"]["description"],
            workflow.parameters["properties"]["source"]["description"],
        )

    delegate, workflow = descriptions()
    assert "Omit model on self-copies" not in delegate + workflow
    config.agents["leader"].default_subagent_model = "default"
    note = "Omit model on self-copies to use default unless the profile sets it."
    assert descriptions() == (
        f"{delegate} Fresh self-copy default: default (unless the profile sets it).",
        f"{workflow}\n{note}",
    )
    config.agents["leader"].delegate_to = ["worker"]
    assert descriptions() == (delegate.replace(" [self-copy default]", ""), f"{workflow}\n{note}")


@pytest.mark.asyncio
@pytest.mark.parametrize("through_loop", [False, True], ids=["direct-tool", "inline-turn"])
@pytest.mark.parametrize("agent_name", [None, "worker"], ids=["self", "named"])
@pytest.mark.parametrize("model", [None, "alternate", "alternate@high", "missing", "alternate@xhigh", "", "   "])
async def test_subagent_model_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    through_loop: bool,
    agent_name: str | None,
    model: str | None,
) -> None:
    """Valid aliases select the provider; invalid aliases cannot create child state."""
    config = Config(
        agents={
            "leader": AgentConfig(display_name="Leader", delegate_to=["leader", "worker"]),
            "worker": AgentConfig(display_name="Worker"),
        },
        models={
            "default": ModelConfig(provider="openai", id="gpt-6-astra"),
            "alternate": ModelConfig(
                provider="anthropic",
                id="claude-sonnet-5",
                reasoning=ReasoningConfig(levels=["low", "high"], default="low"),
            ),
        },
        defaults=DefaultsConfig(tools=[]),
        memory={"backend": "none"},
    )
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    identity = _identity()
    set_thread_model_override(
        paths,
        thread_id="$thread",
        model_name="default",
        entity_names=("leader", "worker"),
        config=config,
    )
    parent = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate", task="Report", agent_name=agent_name, model=model)),
            answer("Parent done"),
        ],
    )
    built_models: list[str] = []

    def build(
        _config: Config,
        _paths: RuntimePaths,
        model_name: str,
        execution_identity: ToolExecutionIdentity | None = None,
    ) -> ModelProvider:
        if execution_identity is not None and execution_identity.session_id == identity.session_id:
            return parent
        built_models.append(model_name)
        return ScriptedModel([answer(f"Answer from {model_name}")])

    monkeypatch.setattr("mindroom.providers.registry.build_model_provider", build)

    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
        if through_loop:
            text = await respond(
                "leader",
                "Delegate",
                config=config,
                runtime_paths=paths,
                identity=identity,
                run_id="parent-run",
            )
            assert isinstance(text, str)
            assert text == "🔧 `run_subagent` [1]\n\nParent done"
            stored = create_session_storage("leader", config, paths, identity).get_run("parent-run")
            assert isinstance(stored, RunRecord)
            assert stored.status is RunStatus.completed
            result = next(str(tool.result) for tool in stored.tools or () if tool.tool_name == "run_subagent")
        else:
            toolkit = DelegateTools(
                "leader",
                paths,
                config,
                agent_workspace_root_path(paths.storage_root, "leader"),
                execution_identity=identity,
                delegation_executor=default_delegation_executor(),
            )
            outcome = await toolkit.run_subagent(task="Report", agent_name=agent_name, model=model)
            result = outcome if model in (None, "alternate", "alternate@high") else direct_failure_text(outcome)

    records = list(tmp_path.glob("agents/*/workspace/.mindroom/delegations/*/*/run.json"))
    handles = list((paths.storage_root / "subagent_sessions").glob("*.json"))
    if model in (None, "alternate", "alternate@high"):
        expected_model = model or "default"
        assert f"Answer from {expected_model}" in result
        assert built_models == [expected_model]
        assert len(records) == len(handles) == 1
        record = json.loads(records[0].read_text())
        assert record["model_name"] == expected_model
        assert record["child_agent_name"] == (agent_name or "leader")
        assert record["caller_agent_name"] == "leader"
        assert json.loads(handles[0].read_text())["child"]["model_name"] == expected_model
    elif model == "alternate@xhigh":
        assert "Cannot delegate: unsupported level 'xhigh' for alternate; supported: low, high." in result
        assert built_models == []
        assert not records
        assert not handles
    else:
        assert "Unknown model" in result
        assert "alternate" not in result
        assert "default" not in result
        assert built_models == []
        assert not records
        assert not handles
    assert config.agents["leader"].model == config.agents["worker"].model == "default"


def test_run_subagent_offers_model_aliases_with_ids_and_reasoning_levels(tmp_path: Path) -> None:
    """The alias has its ID, reasoning levels, default marker, and configured context and rates."""
    config = Config(
        agents={"leader": AgentConfig(display_name="Leader", delegate_to=["leader"])},
        models={
            "sol": ModelConfig(
                provider="openrouter",
                id="openai/gpt-6.2-sol",
                reasoning=ReasoningConfig(levels=["low", "high"], default="high"),
                context_window=200_000,
                pricing=ModelPricing(input=2, output=8, cache_read=0.2),
            ),
            "devstral": ModelConfig(provider="ollama", id="devstral"),
            "default": ModelConfig(provider="anthropic", id="claude-opus-5-6"),
            "unspecified": ModelConfig(provider="openai", id=""),
        },
        defaults=DefaultsConfig(tools=[]),
    )
    paths = _runtime_paths(tmp_path)
    workspace = agent_workspace_root_path(paths.storage_root, "leader")
    function = toolkit_offers(DelegateTools("leader", paths, config, workspace), "run_subagent")

    assert function.parameters["properties"]["model"]["description"] == (
        "Model name or name@level override. "
        "Available models (append @<level> for reasoning effort; * = default): "
        "default (claude-opus-5-6) [self-copy default]: unknown ctx, unknown rates; "
        "devstral: unknown ctx, unknown rates; "
        "sol[low|*high] (openai/gpt-6.2-sol): 200k ctx, 2/8/0.2/2; "
        "unspecified (unknown ID): unknown ctx, unknown rates "
        "(rates in USD/1M tokens: input/output/cache-read/cache-write)."
    )


@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.asyncio
async def test_run_subagent_description_fits_when_all_options_are_offered(tmp_path: Path) -> None:
    """Full Matrix delegation guidance fits Claude Code's limit with all options and large catalogs."""
    reasoning_models = {
        f"reasoning-model-{index:02d}": ModelConfig(
            provider="codex",
            id="gpt-6.2-sol",
            reasoning=ReasoningConfig(levels=["low", "high"], default="low"),
        )
        for index in range(48)
    }
    config = Config(
        agents={
            "leader": AgentConfig(
                display_name="Leader",
                delegate_to=["leader"],
                tools=["shell"],
                dedicated_subagent_workers=True,
            ),
        },
        models={
            "default": ModelConfig(provider="openai", id="gpt-6-astra"),
            **reasoning_models,
        },
        defaults=DefaultsConfig(tools=[]),
    )
    paths = replace(
        _runtime_paths(tmp_path),
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30",
            "MINDROOM_API_KEY": "fake-test-key",
            "MINDROOM_AGENT_CLI_PRIMARY_URL": "http://primary.test",
        },
    )
    workspace = agent_workspace_root_path(paths.storage_root, "leader")
    profiles = workspace / "subagents"
    profiles.mkdir(parents=True)
    for name in ("critic", "verifier"):
        details = "Checks correctness and clarity. " * 10
        (profiles / f"{name}.md").write_text(f"---\ndescription: {details}\n---\nReview the work.\n")

    runtime = await tool_job_runtime(tmp_path)
    try:
        with background_runtime_scope(paths, runtime), idle_worker_cleanup_owner():
            function = toolkit_offers(
                DelegateTools("leader", paths, config, workspace, execution_identity=_identity(), calls_as_jobs=True),
                "run_subagent",
            )
    finally:
        await runtime.shutdown()
    description = function.description

    assert description is not None
    assert len(description) <= 2048
    assert "No new Matrix thread." in description
    assert "Waits inline" not in description
    assert "background_after" not in description
    assert "Subagents that run at the same time can message each other." in description
    assert "Matrix approvals pause the child." in description
    assert "stable subagent ID and audit ref" in description
    assert "Available models" not in description
    assert "Saved profiles" not in description
    assert "dedicated_worker" not in description

    properties = function.parameters["properties"]
    assert {"minimal", "system_prompt", "mount_dir", "mount_read_only"} <= properties.keys()
    assert properties["minimal"]["description"].startswith("All targets: short prompt")
    assert properties["minimal"]["description"].endswith("sandbox=true: Bash-only sandbox.")
    assert "Explicit model or minimal=true overrides." in properties["profile"]["description"]
    assert "follow-ups reuse it until idle timeout" in properties["dedicated_worker"]["description"]
    assert "small, standard, or large" in properties["resource_profile"]["description"]
    assert "no credentials" in properties["sandbox"]["description"]
    assert "workspace outside mount_dir" in properties["sandbox"]["description"]
    assert "critic: Checks correctness" in properties["profile"]["description"]
    assert "verifier: Checks correctness" in properties["profile"]["description"]
    model_description = properties["model"]["description"]
    assert (
        "Available models (append @<level> for reasoning effort; * = default): "
        "default (gpt-6-astra) [self-copy default]: unknown ctx, unknown rates; " in model_description
    )
    for name in reasoning_models:
        assert f"{name}[*low|high] (gpt-6.2-sol)" in model_description


@pytest.mark.asyncio
async def test_fenced_default_does_not_hide_delegation_tools(tmp_path: Path, restricted_config: Config) -> None:
    """A turn explicitly using an allowed alias keeps both toolkits when its room default is fenced."""
    config, paths, identity = restricted_config, _runtime_paths(tmp_path), _identity()
    caller = config.agents["leader"]
    caller.allowed_models = ["default"]
    caller.default_subagent_model = None
    set_room_model_override(paths, room_id="!room:example.org", model_name="plain")
    context = replace(
        _delegate_runtime_context(config, paths, execution_identity=identity),
        active_model_name="default",
    )
    with tool_runtime_context(context):
        delegate = DelegateTools("leader", paths, config, tmp_path, execution_identity=identity)
        workflow = WorkflowTools(config, "leader", identity.room_id, paths)
        run = toolkit_offers(delegate, "run_subagent").parameters["properties"]["model"]["description"]
        write = toolkit_offers(workflow, "workflow_write").parameters["properties"]["source"]["description"]
        help_text = await workflow.workflow_read(action="help")
    assert all("[self-copy default" not in text for text in (run, write, help_text))
