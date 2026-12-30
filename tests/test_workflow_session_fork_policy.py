"""Authorization and provider route pinning for workflow session forks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from typing import TYPE_CHECKING

import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.main import Config
from mindroom.config.models import CompactionConfig, ModelConfig, ModelPricing, ToolConfigEntry
from mindroom.delegation.background import delegation_child
from mindroom.delegation.fork_policy import SessionForkError, _model_routes, fork_policy, validate_fork_policy
from mindroom.delegation.lifecycle import prepare_child_turn, running_child_run
from mindroom.delegation.sessions import SubagentSessionError, reserve_subagent_turn
from mindroom.delegation.state import child_execution_identity
from mindroom.delegation.storage import freeze_delegation_storage, open_child_storage
from mindroom.delegation.targets import lookup_follow_up_target
from mindroom.mcp.config import MCPServerConfig
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.workers.placements import placement_for_session
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.delegation_helpers import _runtime_paths
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.fakes.summary_model import formatted_summary, summary_model
from tests.support.turn_mocks import install_model_providers
from tests.workflow_fork_helpers import ask, configure_model_switch, fork
from tests.workflow_fork_helpers import stack as stack  # noqa: PLC0414 - pytest registers the imported fixture
from tests.workflow_helpers import NodeFailed, workflow_stack

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.delegation.state import DelegationChild
    from tests.workflow_helpers import WorkflowStack


def _legacy_zone_pin(child: DelegationChild, config: Config) -> str:
    """Compute a pre-upgrade pin, which always included the caller's zone."""
    scoped = config.resolve_agent(child.child_agent_name)
    caller = config.get_agent(child.caller_agent_name)
    policy = [
        asdict(replace(child_execution_identity(child), session_id=None)),
        child.storage_bindings,
        freeze_delegation_storage(config, (child.caller_agent_name, child.child_agent_name)),
        child.agent_mode,
        None,  # No persona.
        False,  # No dedicated worker.
        None,  # No worker resource profile.
        None,  # No worker sandbox.
        config.get_agent(child.child_agent_name).model_dump(mode="json"),
        scoped.memory_backend,
        scoped.tools.tool_names,
        scoped.tools.injected,
        caller.allow_ai_tags,
        None,  # No instance AI policy.
        {},  # No MCP servers.
        config.defaults.model_dump(mode="json"),
        config.tool_approval.model_dump(mode="json"),
        _model_routes(child, config, scoped.history_settings.compaction_config.model),
        [],  # No plugins.
    ]
    return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@pytest.mark.parametrize(
    ("target", "zone"),
    [("helper", ["local"]), ("helper", None), ("leader", ["local"])],
    ids=["cross-agent-zoned", "cross-agent-unzoned", "self-copy"],
)
def test_retained_fork_pins_only_the_caller_zone_that_still_applies(
    tmp_path: Path,
    target: str,
    zone: list[str] | None,
) -> None:
    """Refuse old cross-agent pins made under a caller zone without invalidating unchanged policy."""
    config = Config(agents={"leader": AgentConfig(display_name="Leader"), "helper": AgentConfig(display_name="Helper")})
    owner = ToolExecutionIdentity("matrix", "leader", "@alice:example.org", "!room:example.org", None, None, "parent")
    child = prepare_child_turn(
        "leader",
        target,
        "task",
        owner=owner,
        config=config,
        runtime_paths=_runtime_paths(tmp_path),
        depth=0,
        budget_monitor=None,
        model=None,
        agent_mode="standard",
        previous=None,
        persona=None,
    )
    caller = config.agents["leader"]
    unzoned_pin = _legacy_zone_pin(child, config)
    caller.allow_ai_tags = zone
    child.workflow_fork_policy = _legacy_zone_pin(child, config)
    if target != "leader" and zone is not None:
        with pytest.raises(SessionForkError, match="policy changed"):
            validate_fork_policy(child, config)
        assert fork_policy(child, config) == unzoned_pin
    else:
        validate_fork_policy(child, config)
        if target == "leader":
            assert fork_policy(child, config) != unzoned_pin


@pytest.mark.asyncio
async def test_only_the_workflow_can_continue_a_fork_session(stack: WorkflowStack) -> None:
    """A branch's exposed ID cannot admit external work, but an ordinary handle and a branch ask still work."""
    model = stack.child_script(answer("source"), answer("branch"), answer("follow-up"))
    await stack.result("@0", "session", {"name": "parent"})
    await stack.result("@1", "turn", ask("@0", 1, "Investigate"))
    await stack.result("@2", "session", fork("@0", 1, "branch"))
    await stack.result("@3", "turn", ask("@2", 1, "Branch question"))

    context = stack.context
    for key in ("@1", "@3"):
        child = delegation_child(stack.node_job(key))
        lookup = await lookup_follow_up_target(
            {"subagent_id": child.subagent_id, "message": "An external follow-up"},
            owner=context.execution_identity,
            config=context.config,
            runtime_paths=context.runtime_paths,
            depth=0,
        )
        if key == "@1":
            target = lookup.target
            assert target is not None
            assert target.previous_child is not None
            assert target.previous_child.delegation_id == child.delegation_id
        else:
            assert lookup.refusal is not None
            assert "workflow" in lookup.refusal

    branch = delegation_child(stack.node_job("@3"))
    assert branch.workflow_fork_policy is not None
    for changed in (replace(branch, workflow_run_id=None), replace(branch, workflow_fork_policy=None)):
        with pytest.raises(SubagentSessionError, match="ownership or policy"):
            await reserve_subagent_turn(changed, owner=context.execution_identity, runtime_paths=context.runtime_paths)

    assert await stack.result("@4", "turn", ask("@2", 2, "Another branch question")) == "follow-up"
    assert [m.content for m in model.requests[-1].messages if m.role == "assistant"] == ["source", "branch"]


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [False, True])
async def test_fork_only_switches_to_a_pinned_model(stack: WorkflowStack, changed: bool) -> None:
    """A model available to thread_model must be pinned before a branch can send inherited history."""
    switch = configure_model_switch(stack)
    config = stack.context.config
    model = stack.child_script(answer("Parent finding"), calls(switch), answer("Alternate answer"), answer("Follow-up"))
    await stack.result("@0", "session", {"name": "root", "model": "default"})
    await stack.result("@1", "turn", ask("@0", 1, "Investigate"))
    await stack.result("@2", "session", fork("@0", 1, "branch"))
    if changed:
        live = config.model_copy(deep=True)
        live.models["alternate"].host = "https://replacement.example.test"
        stack.context = replace(stack.context, config_provider=lambda: live)
        with pytest.raises(NodeFailed, match="model, persona, tools or worker policy changed"):
            await stack.result("@3", "turn", ask("@2", 1, "Extend the finding"))
        assert len(model.requests) == 1
    else:
        assert await stack.result("@3", "turn", ask("@2", 1, "Extend the finding")) == "Alternate answer"
        assert await stack.result("@4", "turn", ask("@2", 2, "Follow up")) == "Follow-up"
        assert all(
            any(message.content == "Parent finding" for message in request.messages) for request in model.requests[1:]
        )


@pytest.mark.asyncio
async def test_ordinary_immediate_switch_can_use_a_newly_allowed_configured_model(stack: WorkflowStack) -> None:
    """A live grant permits ordinary work, not replay certification under the old allowlist."""
    switch = configure_model_switch(stack)
    config = live = stack.context.config
    caller = stack.context.agent_name
    config.agents[caller].allowed_subagent_models = ["default"]
    stack.context = replace(stack.context, config_provider=lambda: live)

    async def widen() -> None:
        nonlocal live
        live = config.model_copy(deep=True)
        live.agents[caller].allowed_subagent_models = ["default", "alternate"]

    async def restore() -> None:
        nonlocal live
        live = config

    alternate = ScriptedModel([[Await(restore), *answer("switched answer")]])
    stack.models["alternate"] = alternate
    stack.child_script([Await(widen), *calls(switch)], answer("did not switch"))
    await stack.result("@0", "session", {"name": "parent", "model": "default"})
    assert await stack.result("@1", "turn", ask("@0", 1, "Investigate")) == "switched answer"
    assert alternate.requests
    with pytest.raises(NodeFailed, match="exact session history is unavailable"):
        await stack.result("@2", "session", fork("@0", 1, "branch"))


@pytest.mark.asyncio
@pytest.mark.parametrize("widened", [True, False], ids=["widened", "narrowed"])
async def test_branch_switch_respects_initial_and_live_allowlist(stack: WorkflowStack, widened: bool) -> None:
    """Only the current model receives inherited history after a mid-turn allowlist reload."""
    switch = configure_model_switch(stack)
    config = stack.context.config
    caller_name = stack.context.agent_name
    both = ["default", "alternate"]
    config.agents[caller_name].allowed_subagent_models = ["default"] if widened else both
    live = config
    stack.context = replace(stack.context, config_provider=lambda: live)

    async def reload_allowlist() -> None:
        nonlocal live
        live = config.model_copy(deep=True)
        live.agents[caller_name].allowed_subagent_models = both if widened else ["default"]

    alternate = ScriptedModel([answer("wrong destination")])
    stack.models["alternate"] = alternate
    model = stack.child_script(
        answer("parent finding"),
        [Await(reload_allowlist), *calls(switch)],
        answer("branch finding"),
    )
    await stack.result("@0", "session", {"name": "parent", "model": "default"})
    await stack.result("@1", "turn", ask("@0", 1, "Investigate"))
    await stack.result("@2", "session", fork("@0", 1, "branch"))

    assert await stack.result("@3", "turn", ask("@2", 1, "Extend")) == "branch finding"
    assert not alternate.requests
    continued = model.requests[-1]
    assert any(message.content == "parent finding" for message in continued.messages)
    (receipt,) = [message for message in continued.messages if message.tool_call_id == "switch"]
    assert "Model is not allowed" in receipt.get_content_string()


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [True, False], ids=["mixed-policy", "same-policy"])
async def test_mixed_policy_source_correction_cannot_be_forked(stack: WorkflowStack, changed: bool) -> None:
    """A repaired ordinary answer still succeeds; it only forms a cut if both runs used the same policy."""
    config = live = stack.context.config
    stack.context = replace(stack.context, config_provider=lambda: live)

    async def reload_destination() -> None:
        nonlocal live
        if changed:
            live = config.model_copy(deep=True)
            live.models["default"].host = "https://replacement.example.test"

    model = stack.child_script([Await(reload_destination), *answer("not a boolean")], answer("true"), answer("branch"))
    await stack.result("@0", "session", {"name": "parent"})
    assert await stack.result("@1", "turn", ask("@0", 1, "Investigate") | {"schema": {"type": "boolean"}}) is True
    if changed:
        with pytest.raises(NodeFailed, match="Cannot fork"):
            await stack.result("@2", "session", fork("@0", 1, "branch"))
        live = config
        with pytest.raises(NodeFailed, match="Cannot fork"):
            await stack.result("@3", "session", fork("@0", 1, "branch"))
        assert len(model.requests) == 2
    else:
        await stack.result("@2", "session", fork("@0", 1, "branch"))
        assert await stack.result("@3", "turn", ask("@2", 1, "Extend")) == "branch"
        assert [message.content for message in model.requests[-1].messages if message.role == "assistant"] == [
            "not a boolean",
            "true",
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("toolkit", ["memory", "mcp"])
async def test_fork_refuses_widened_global_tool_config(stack: WorkflowStack, toolkit: str) -> None:
    """Reloads must not broaden a fork's tool ceiling through an inherited setting."""
    config = stack.context.config
    caller = config.agents[stack.context.agent_name]
    if toolkit == "memory":
        caller.tools = [*caller.tools, "memory"]
        config.memory.backend = "none"
    else:
        caller.tools = [*caller.tools, "mcp_catalog"]
        config.mcp_servers["catalog"] = MCPServerConfig(
            transport="streamable-http",
            url="https://mcp.example.test",
            include_tools=["read"],
        )
    await stack.result("@0", "session", {"name": "root"})
    await stack.result("@1", "session", fork("@0", 0, "branch"))
    live = config.model_copy(deep=True)
    if toolkit == "memory":
        live.memory.backend = "mem0"
    else:
        catalog = live.mcp_servers["catalog"]
        live.mcp_servers["catalog"] = catalog.model_copy(update={"include_tools": ("read", "write")})
    stack.context = replace(stack.context, config_provider=lambda: live)
    model = stack.child_script(answer("Must not run"))
    with pytest.raises(NodeFailed, match="model, persona, tools or worker policy changed"):
        await stack.result("@2", "turn", ask("@1", 1, "Continue"))
    assert not model.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["grant-revoked", "placement-unavailable", "ordinary-fallback"])
async def test_fork_pins_dedicated_worker_placement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """The bound placement, not just the requested worker, must agree with a fork's policy."""
    with workflow_stack(
        tmp_path,
        extra_tools=("workflow",),
        other_agents=("helper",),
        delegate_to=("helper",),
        process_env={"MINDROOM_WORKER_BACKEND": "docker", "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30"},
        require_approval=(),
    ) as sibling:
        config = live = sibling.context.config
        caller = sibling.context.agent_name
        config.agents[caller].dedicated_subagent_workers = True
        sibling.context = replace(sibling.context, config_provider=lambda: live)
        await sibling.open_jobs()
        sibling.script_agents(monkeypatch)
        await sibling.start()

        async def check_fallback() -> None:
            current = running_child_run()
            assert current is not None
            assert placement_for_session(current.child.session_id) is None

        model = sibling.child_script(answer("Source"), answer("Branch"), agent="helper")
        try:
            with idle_worker_cleanup_owner():
                await sibling.result("@0", "session", {"name": "parent", "agent": "helper", "dedicated_worker": True})
                await sibling.result("@1", "turn", ask("@0", 1, "Investigate"))
                if case != "ordinary-fallback":
                    await sibling.result("@2", "session", fork("@0", 1, "branch"))
                    await sibling.result("@3", "turn", ask("@2", 1, "Explore"))
                if case == "grant-revoked":
                    live = config.model_copy(deep=True)
                    live.agents[caller].dedicated_subagent_workers = False
                    model = sibling.child_script(answer("Fallback"), agent="helper")
                    with pytest.raises(NodeFailed, match=r"worker policy changed|dedicated worker"):
                        await sibling.result("@4", "turn", ask("@2", 2, "Continue"))
                    assert not model.requests
            if case == "placement-unavailable":
                model = sibling.child_script(answer("Fallback"), agent="helper")
                with pytest.raises(NodeFailed, match="dedicated worker"):
                    await sibling.result("@4", "turn", ask("@2", 2, "Continue"))
                assert not model.requests
            elif case == "ordinary-fallback":
                sibling.child_script([Await(check_fallback), *answer("Ordinary fallback")], agent="helper")
                assert await sibling.result("@2", "turn", ask("@0", 2, "Continue")) == "Ordinary fallback"
                with (
                    idle_worker_cleanup_owner(),
                    pytest.raises(NodeFailed, match="exact session history is unavailable"),
                ):
                    await sibling.result("@3", "session", fork("@0", 2, "branch"))
        finally:
            await sibling.close()


@pytest.mark.asyncio
async def test_fork_refuses_explicit_model_grant_for_an_existing_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unchanged destination closure does not let a sibling choose a fallback explicitly after reload."""
    with workflow_stack(
        tmp_path,
        extra_tools=("workflow",),
        other_agents=("helper",),
        delegate_to=("helper",),
        require_approval=(),
    ) as sibling:
        config = sibling.context.config
        caller = sibling.context.agent_name
        config.agents[caller].allowed_subagent_models = ["default"]
        config.agents["helper"].tools.append(ToolConfigEntry(name="thread_model"))
        config.models["default"].fallbacks = ["backup"]
        config.models["backup"] = ModelConfig(provider="openai", id="backup-model")
        switch = tool_call("thread_model", "switch", action="switch", model_name="backup", when="after-toolcall")
        await sibling.open_jobs()
        sibling.script_agents(monkeypatch)
        model = sibling.child_script(answer("source finding"), calls(switch), answer("branch finding"), agent="helper")
        await sibling.start()
        try:
            session = {"name": "parent", "agent": "helper", "model": "default"}
            await sibling.result("@0", "session", session)
            assert await sibling.result("@1", "turn", ask("@0", 1, "Investigate")) == "source finding"
            await sibling.result("@2", "session", fork("@0", 1, "branch"))

            live = config.model_copy(deep=True)
            live.agents[caller].allowed_subagent_models = ["default", "backup"]
            sibling.context = replace(sibling.context, config_provider=lambda: live)
            with pytest.raises(NodeFailed, match="model, persona, tools or worker policy changed"):
                await sibling.result("@3", "turn", ask("@2", 1, "Explore the finding"))
            assert len(model.requests) == 1
        finally:
            await sibling.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["transitive", "budget"])
async def test_fork_rejects_changed_fallback_destination(stack: WorkflowStack, route: str) -> None:
    """An unchanged requested alias does not authorize a replacement endpoint in either fallback chain."""
    config = stack.context.config
    config.agents[stack.context.agent_name].allowed_subagent_models = ["default"]
    primary = config.models["default"]
    config.models["backup"] = primary.model_copy(update={"host": "https://original.example.test"})
    if route == "budget":
        primary.pricing = ModelPricing(input=1, output=1)
        config.budgets = BudgetsConfig(monthly_limit_usd=0, fallback_model="backup")
    else:
        primary.fallbacks = ["intermediate"]
        config.models["intermediate"] = primary.model_copy(update={"fallbacks": ["backup"]})
    model = stack.child_script(answer("first finding"), answer("must not run"))
    await stack.result("@0", "session", {"name": "root", "model": "default"})
    await stack.result("@1", "turn", ask("@0", 1, "investigate"))
    if route == "budget":
        assert delegation_child(stack.node_job("@1")).model_name == "backup"
    await stack.result("@2", "session", fork("@0", 1, "branch"))
    live = config.model_copy(deep=True)
    live.models["backup"].host = "https://replacement.example.test"
    stack.context = replace(stack.context, config_provider=lambda: live)

    with pytest.raises(NodeFailed, match="model, persona, tools or worker policy changed"):
        await stack.result("@3", "turn", ask("@2", 1, "extend"))
    assert len(model.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [None, "summary", "summary-backup", "mid-turn"])
async def test_fork_compaction_uses_only_pinned_destinations(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    changed: str | None,
) -> None:
    """The first branch ask can compact inherited history only on the pinned routes."""
    config = stack.context.config
    config.agents[stack.context.agent_name].allowed_subagent_models = ["default"]
    config.models["default"] = ModelConfig(provider="openai", id="child-model", context_window=12_000)
    config.models["summary"] = ModelConfig(
        provider="openai",
        id="summary-model",
        context_window=16_000,
        fallbacks=["summary-backup"],
    )
    config.models["summary-backup"] = ModelConfig(provider="openai", id="backup-model", context_window=16_000)
    config.defaults.compaction = CompactionConfig(model="summary", replay_window_tokens=4_000, reserve_tokens=0)
    summary = summary_model(formatted_summary("Condensed finding"), default=None)
    install_model_providers(monkeypatch, {"summary": summary})
    live = config
    stack.context = replace(stack.context, config_provider=lambda: live)

    def replace_route(route: str) -> None:
        nonlocal live
        live = config.model_copy(deep=True)
        live.models[route].host = "https://replacement.example.test"

    async def reload_if_needed() -> None:
        if changed == "mid-turn":
            replace_route("summary")

    sentinel = "invented-saffron-2937"
    stack.counting_tool.answers.extend([sentinel, "More details"])
    large_step = calls(tool_call("answer", "branch-finding"), content="Report entry. " * 1_250)
    model = stack.child_script(
        calls(tool_call("answer", "finding")),
        answer("Investigated"),
        [Await(reload_if_needed), *large_step],
        answer("Extended"),
        answer("Continued after compaction"),
    )
    await stack.result("@0", "session", {"name": "root"})
    await stack.result("@1", "turn", ask("@0", 1, "Investigate"))
    await stack.result("@2", "session", fork("@0", 1, "branch"))
    assert not summary.requests
    branch_ask = ask("@2", 1, "Extend the finding")
    if changed is None:
        assert await stack.result("@3", "turn", branch_ask) == "Extended"
        (fold,) = summary.requests
        assert any(sentinel in message.get_content_string() for message in fold.messages)
        child = delegation_child(stack.node_job("@3"))
        storage = open_child_storage(config, stack.context.runtime_paths, child_execution_identity(child))
        local = storage.load_session(child.session_id)
        assert local is not None
        assert local.summary is not None
        assert await stack.result("@4", "turn", ask("@2", 2, "Follow up")) == "Continued after compaction"
        assert any("Condensed finding" in message.get_content_string() for message in model.requests[-1].messages)
        with pytest.raises(NodeFailed, match="exact session history is unavailable"):
            await stack.result("@5", "session", fork("@2", 2, "nested"))
    elif changed == "mid-turn":
        # A failed fold can still leave a viable request on the turn's already-bound chat route.
        assert await stack.result("@3", "turn", branch_ask) == "Extended"
        assert not summary.requests
        assert any(message.role == "tool" and message.content == sentinel for message in model.requests[-1].messages)
    else:
        replace_route(changed)
        with pytest.raises(NodeFailed, match="model, persona, tools or worker policy changed"):
            await stack.result("@3", "turn", branch_ask)
        assert not summary.requests
        assert len(model.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke_model", [True, False], ids=["revoked-model", "widened-tools"])
async def test_fork_reauthorizes_before_a_child_can_start(stack: WorkflowStack, revoke_model: bool) -> None:
    """A stale fork cannot send history on a now-forbidden model or under widened tool policy."""
    model = stack.child_script(answer("condition found"))
    await stack.result("@0", "session", {"name": "root", "model": "default"})
    await stack.result("@1", "turn", ask("@0", 1, "investigate"))
    await stack.result("@2", "session", fork("@0", 1, "branch"))
    live = stack.context.config.model_copy(deep=True)
    caller = live.agents[stack.context.agent_name]
    if revoke_model:
        live.models["alternate"] = live.models["default"]
        caller.allowed_subagent_models = ["alternate"]
    else:
        caller.tools = [*caller.tools, "thread_model"]
    stack.context = replace(stack.context, config_provider=lambda: live)
    diagnostic = "model is not allowed" if revoke_model else "tools or worker policy changed"
    with pytest.raises(NodeFailed, match=diagnostic):
        await stack.result("@3", "turn", ask("@2", 1, "extend"))
    assert len(model.requests) == 1
    node = stack.store.get_node(stack.run_id, "@3")
    assert node is not None
    assert node.handle is None
