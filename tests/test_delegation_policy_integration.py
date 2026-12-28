"""Tests for the ``delegation:before_dispatch`` delegation admissions that emit the policy hook."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any

import pytest

from mindroom.ai_policy import agent_ai_policy_scope
from mindroom.approval import manager as approval_manager
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.constants import subagent_sessions_dir
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation.background import delegation_child
from mindroom.delegation.lifecycle import ChildRunObservation
from mindroom.delegation.policy import DispatchRouteSnapshot, recheck_steering_models
from mindroom.delegation.recovery import read_child_run
from mindroom.delegation.sessions import _owner
from mindroom.delegation.state import DelegationChild, SubagentPersona
from mindroom.delegation.steering import (
    MAX_PENDING_STEERS,
    MAX_TOTAL_STEERS_PER_TURN,
    SteeringNote,
    SteeringReceipt,
    find_steering_channel,
    steering_channel,
)
from mindroom.durable_write import write_json_file_durable
from mindroom.event_journal.approval_calls import BackgroundApprovalDecision
from mindroom.hooks.context import (
    DelegationBeforeDispatchContext,
    HookBindings,
)
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import (
    EVENT_DELEGATION_BEFORE_DISPATCH,
)
from mindroom.llm.errors import AuthenticationFailed
from mindroom.llm.runs import RunStatus
from mindroom.providers import registry
from mindroom.thread_models import resolve_thread_model_override
from mindroom.tool_jobs.results import read_result_payload
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import (
    agent_workspace_root_path,
    serialize_tool_execution_identity,
)
from tests.delegation_helpers import (
    _delegate_runtime_context,
    _runtime_paths,
    default_delegation_executor,
    registered_report_tool,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.support.plugins import publish_hook_plugin, publish_test_plugins
from tests.support.turn_mocks import install_model_providers
from tests.test_background_subagent_behavior import _IDENTITY as _JOB_IDENTITY
from tests.test_background_subagent_behavior import _Conversation
from tests.test_delegate_tools import _make_config
from tests.test_delegation_direct_audit import _identity
from tests.tool_job_helpers import (
    JOB_TEST_TIMEOUT,
    DelegatingLeader,
    JobApprovalCards,
    answer_of,
    delegating_config,
    wait_for_status,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.registry import HookRegistry
    from mindroom.llm.provider import ModelProvider
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

# Synthetic PEM marker for the policy tests. Built from fragments so no literal
# PEM private-key header appears in the diff; secret scanners flag those headers
# even in test fixtures.
_PRIVATE_KEY_MARKER = "-" * 5 + "BEGIN " + "PRIVATE " + "KEY" + " " + "-" * 5


@contextmanager
def _denying_plugin(config: Config, paths: RuntimePaths, name: str) -> Iterator[None]:
    """Publish a plugin whose one hook denies any brief carrying a private key, for the duration of the block."""

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def deny_secrets(ctx: DelegationBeforeDispatchContext) -> None:
        if _PRIVATE_KEY_MARKER in ctx.task:
            ctx.deny("That brief carries a private key.")

    view = publish_hook_plugin(config, paths, name, [deny_secrets])
    config.plugins = [entry for entry in config.plugins if entry.path != f"./plugins/{name}"]
    _PUBLISHED_REGISTRIES.append(view.hooks)
    try:
        yield
    finally:
        _PUBLISHED_REGISTRIES.clear()


_PUBLISHED_REGISTRIES: list[HookRegistry] = []


def _stored_child(
    paths: RuntimePaths,
    *,
    status: str = "completed",
    persona: SubagentPersona | None = None,
    dedicated_worker: bool = False,
    forked_from_subagent_id: str | None = None,
) -> str:
    """Write one child session for ``leader`` and return its subagent ID."""
    subagent_id = "a" * 32
    child = DelegationChild(
        delegation_id="d" * 32,
        parent_tool_call_id="call",
        caller_agent_name="leader",
        child_agent_name="child",
        task="Write the report.",
        session_id=f"delegate:leader:child:{subagent_id}",
        run_id="e" * 32,
        model_name="default",
        requested_model_name="default",
        depth=1,
        execution_identity=serialize_tool_execution_identity(
            replace(_identity(), agent_name="child", session_id=f"delegate:leader:child:{subagent_id}"),
        ),
        subagent_id=subagent_id,
        agent_mode="standard",
        persona=persona,
        dedicated_worker=dedicated_worker,
        forked_from_subagent_id=forked_from_subagent_id,
        status=status,
        result=None if status == "running" else "Done.",
    )
    write_json_file_durable(
        paths.storage_root / "subagent_sessions" / f"{subagent_id}.json",
        {"owner": _owner(replace(_identity(), transport_agent_name="leader")), "child": asdict(child)},
    )
    return subagent_id


def _context_for(config: Config, paths: RuntimePaths) -> ToolRuntimeContext:
    """Return the leader's tool context, carrying the registries the block published."""
    registries = tuple(_PUBLISHED_REGISTRIES)
    context = _delegate_runtime_context(config, paths, execution_identity=_identity(), agent_name="leader")
    return context if not registries else replace(context, hooks=HookBindings(registry=registries[0]))


def _tools(tmp_path: Path) -> tuple[DelegateTools, Config, RuntimePaths]:
    """Return the delegate toolkit of a leader that delegates to ``child``, with no default tools or memory."""
    config = _make_config(
        {
            "leader": AgentConfig(display_name="Leader", delegate_to=["child"]),
            "child": AgentConfig(display_name="Child"),
        },
    )
    paths = _runtime_paths(tmp_path)
    return (
        DelegateTools(
            "leader",
            paths,
            config,
            agent_workspace_root_path(paths.storage_root, "leader"),
            execution_identity=_identity(),
            delegation_executor=default_delegation_executor(),
        ),
        config,
        paths,
    )


@pytest.mark.asyncio
async def test_a_denied_start_creates_no_child(tmp_path: Path) -> None:
    """A denied ``run_subagent`` is refused before MindRoom reserves the child's turn or writes its session."""
    tools, config, paths = _tools(tmp_path)
    private_key_brief = f"See {_PRIVATE_KEY_MARKER} below."

    with _denying_plugin(config, paths, "policy-plugin"), tool_runtime_context(_context_for(config, paths)):
        result = await tools.run_subagent(agent_name="child", task=private_key_brief)

    assert "That brief carries a private key." in str(result)
    assert not list((paths.storage_root / "subagent_sessions").glob("*.json"))
    assert not list(tmp_path.glob("agents/child/workspace/.mindroom/delegations/*/*/run.json"))


@pytest.mark.asyncio
async def test_a_start_policy_sees_the_resolved_child_model_before_any_child_exists(tmp_path: Path) -> None:
    """The policy sees both requested and budget-resolved aliases, while a denial still creates no child."""
    tools, config, paths = _tools(tmp_path)
    config.models["cheap"] = ModelConfig(provider="ollama", id="cheap-model")
    config.models["default"].pricing = ModelPricing(input=1, output=2)
    config.budgets = BudgetsConfig(monthly_limit_usd=0, fallback_model="cheap")
    seen: list[tuple[str | None, str | None]] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def inspect_and_deny(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append((ctx.requested_model, ctx.resolved_model))
        ctx.deny("The deployment policy denied this child.")

    view = publish_hook_plugin(config, paths, "resolved-model-policy", [inspect_and_deny])
    with tool_runtime_context(replace(_context_for(config, paths), hooks=HookBindings(registry=view.hooks))):
        result = await tools.run_subagent(agent_name="child", task="Plan the rollout.", model="default")

    assert "The deployment policy denied this child." in str(result)
    assert seen == [("default", "cheap")]
    assert not list((paths.storage_root / "subagent_sessions").glob("*.json"))


@pytest.mark.asyncio
async def test_a_denied_follow_up_refuses_its_message(tmp_path: Path) -> None:
    """A denied ``continue_subagent`` refuses the new text before the child's session is reopened."""
    tools, config, paths = _tools(tmp_path)
    subagent_id = _stored_child(paths)
    private_key_brief = f"See {_PRIVATE_KEY_MARKER} below."
    # Snapshot the session files before the call so we can verify none are touched.
    before = set((paths.storage_root / "subagent_sessions").glob("*.json"))

    with _denying_plugin(config, paths, "policy-plugin"), tool_runtime_context(_context_for(config, paths)):
        result = await tools.continue_subagent(subagent_id=subagent_id, message=private_key_brief)

    assert "That brief carries a private key." in str(result)
    # The denial must happen before the session is reopened, so no new session files appear.
    after = set((paths.storage_root / "subagent_sessions").glob("*.json"))
    assert before == after, "A denied follow-up must not create or modify session files."


@pytest.mark.asyncio
async def test_a_follow_up_policy_sees_the_childs_saved_authoring_facts(tmp_path: Path) -> None:
    """A ``continue_subagent`` policy check reports the persona, worker, and fork facts of the child it continues."""
    tools, config, paths = _tools(tmp_path)
    persona = SubagentPersona(source_kind="inline", source_name="", system_prompt="Stay abstract.")
    subagent_id = _stored_child(
        paths,
        persona=persona,
        dedicated_worker=True,
        forked_from_subagent_id="b" * 32,
    )
    seen: list[dict[str, object]] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def capture_facts(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append(
            {
                "has_persona_override": ctx.has_persona_override,
                "dedicated_worker": ctx.dedicated_worker,
                "has_fork": ctx.has_fork,
            },
        )

    view = publish_hook_plugin(config, paths, "policy-plugin", [capture_facts])
    config.plugins = [entry for entry in config.plugins if entry.path != "./plugins/policy-plugin"]
    _PUBLISHED_REGISTRIES.append(view.hooks)
    try:
        with tool_runtime_context(_context_for(config, paths)):
            result = await tools.continue_subagent(subagent_id=subagent_id, message="Focus on the rollout plan.")
    finally:
        _PUBLISHED_REGISTRIES.clear()

    # The follow-up is refused by the capturing hook only if it denies; here it only records, so the call proceeds
    # far enough to have passed the policy check with the child's facts. The prepare check and the child runner's
    # restart-style recheck both see them.
    assert "private key" not in str(result).lower()
    assert seen
    assert all(facts == seen[0] for facts in seen)
    assert seen[0] == {"has_persona_override": True, "dedicated_worker": True, "has_fork": True}


@pytest.mark.asyncio
async def test_a_denied_steer_queues_nothing(tmp_path: Path) -> None:
    """A denied ``steer_subagent`` refuses the note and leaves the running child's mailbox empty."""
    tools, config, paths = _tools(tmp_path)
    subagent_id = "a" * 32
    private_key_brief = f"See {_PRIVATE_KEY_MARKER} below."

    seen: list[DelegationBeforeDispatchContext] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def deny_steering(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append(ctx)
        ctx.deny("Do not steer this child.")

    view = publish_hook_plugin(config, paths, "steering-policy", [deny_steering])
    context = replace(_context_for(config, paths), hooks=HookBindings(registry=view.hooks))
    with (
        tool_runtime_context(context),
        steering_channel(
            storage_root=paths.storage_root,
            subagent_id=subagent_id,
            job_id=subagent_id,
            child_agent_name="child",
            caller_agent_name="leader",
            owner=context.execution_identity,
            caller_depth=0,
            storage_bindings={},
            title="Report",
            peers=lambda _prefix: (),
            model_provider=lambda: "default",
            resolved_model_provider=lambda: "cheap",
            has_persona_override=True,
            has_tool_override=True,
            dedicated_worker=True,
            has_fork=True,
            session_id=f"delegate:leader:child:{subagent_id}",
        ) as channel,
    ):
        result = await tools.steer_subagent(subagent_id=subagent_id, message=private_key_brief)
        queued = channel.drain()

    assert "Do not steer this child." in str(result)
    assert not queued
    [dispatch] = seen
    assert (dispatch.operation, dispatch.task, dispatch.subagent_id) == ("steer", private_key_brief, subagent_id)
    assert (dispatch.requested_model, dispatch.resolved_model) == ("default", "cheap")
    assert dispatch.session_id == f"delegate:leader:child:{subagent_id}"
    assert (dispatch.has_persona_override, dispatch.dedicated_worker, dispatch.has_fork) == (True, True, True)
    assert dispatch.has_tool_override


@pytest.mark.asyncio
async def test_a_steer_policy_sees_the_childs_authoring_facts(tmp_path: Path) -> None:
    """A steer dispatch policy sees the persona, worker, and fork facts of the child it steers, not defaults."""
    tools, config, paths = _tools(tmp_path)
    persona = SubagentPersona(source_kind="inline", source_name="", system_prompt="Stay abstract.")
    subagent_id = _stored_child(
        paths,
        status="running",
        persona=persona,
        dedicated_worker=True,
        forked_from_subagent_id="b" * 32,
    )
    seen: list[dict[str, object]] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def capture_facts(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append(
            {
                "has_persona_override": ctx.has_persona_override,
                "dedicated_worker": ctx.dedicated_worker,
                "has_fork": ctx.has_fork,
            },
        )

    view = publish_hook_plugin(config, paths, "policy-plugin", [capture_facts])
    config.plugins = [entry for entry in config.plugins if entry.path != "./plugins/policy-plugin"]
    _PUBLISHED_REGISTRIES.append(view.hooks)
    try:
        context = _context_for(config, paths)
        with (
            tool_runtime_context(context),
            steering_channel(
                storage_root=paths.storage_root,
                subagent_id=subagent_id,
                job_id=subagent_id,
                child_agent_name="child",
                caller_agent_name="leader",
                owner=context.execution_identity,
                caller_depth=0,
                storage_bindings={},
                title="Report",
                peers=lambda _prefix: (),
                has_persona_override=True,
                dedicated_worker=True,
                has_fork=True,
            ),
        ):
            result = await tools.steer_subagent(subagent_id=subagent_id, message="Focus on the rollout plan.")
    finally:
        _PUBLISHED_REGISTRIES.clear()

    assert "queued" in str(result)
    assert seen == [{"has_persona_override": True, "dedicated_worker": True, "has_fork": True}]


@pytest.mark.asyncio
async def test_a_steer_approved_for_one_model_is_refused_on_another(tmp_path: Path) -> None:
    """A queued note whose approved model differs from the child's current model is asked again before delivery.

    The child switched models after the note was queued, so the policy that approved it for the old model does not
    carry: the note is refused on the new route instead of reaching it.
    """
    paths: RuntimePaths = _runtime_paths(tmp_path)
    _, config, _ = _tools(tmp_path)
    config.models["other"] = ModelConfig(provider="openai", id="other-model")

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def deny_on_other(ctx: DelegationBeforeDispatchContext) -> None:
        if ctx.resolved_model == "other":
            ctx.deny("Steering is only allowed on the default model.")

    view = publish_hook_plugin(config, paths, "policy-plugin", [deny_on_other])
    child = DelegationChild(
        delegation_id="d" * 32,
        parent_tool_call_id="call",
        caller_agent_name="leader",
        child_agent_name="child",
        task="Write the report.",
        session_id=f"delegate:leader:child:{'a' * 32}",
        run_id="e" * 32,
        model_name="other",
        requested_model_name="other",
        depth=1,
        execution_identity=serialize_tool_execution_identity(
            replace(_identity(), agent_name="child", session_id=f"delegate:leader:child:{'a' * 32}"),
        ),
        subagent_id="a" * 32,
        agent_mode="standard",
        persona=None,
        status="running",
    )
    context = _delegate_runtime_context(
        config,
        paths,
        execution_identity=_identity(),
        agent_name="child",
        hook_registry=view.hooks,
    )
    observation = ChildRunObservation(child, None, tool_context=context)
    note = SteeringNote(
        seq=1,
        message="Focus on the rollout plan.",
        caller_agent_name="leader",
        created_at="2026-12-27T00:00:00+00:00",
        approved_requested_model="default",
        approved_resolved_model="default",
    )

    peer = replace(note, seq=2, sender_id="b" * 32, sender_title="Peer", approved_requested_model=None)
    with tool_runtime_context(context):
        delivered = await recheck_steering_models(observation, (note, peer))

    assert delivered == (peer,)


@pytest.mark.asyncio
async def test_a_steer_approved_for_the_current_model_is_delivered(tmp_path: Path) -> None:
    """A queued note whose approved model still matches the child's current model is delivered without a recheck."""
    paths: RuntimePaths = _runtime_paths(tmp_path)
    _, config, _ = _tools(tmp_path)

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def deny_on_other(ctx: DelegationBeforeDispatchContext) -> None:
        if ctx.resolved_model == "other":
            ctx.deny("Steering is only allowed on the default model.")

    view = publish_hook_plugin(config, paths, "policy-plugin", [deny_on_other])
    child = DelegationChild(
        delegation_id="d" * 32,
        parent_tool_call_id="call",
        caller_agent_name="leader",
        child_agent_name="child",
        task="Write the report.",
        session_id=f"delegate:leader:child:{'a' * 32}",
        run_id="e" * 32,
        model_name="default",
        requested_model_name="default",
        depth=1,
        execution_identity=serialize_tool_execution_identity(
            replace(_identity(), agent_name="child", session_id=f"delegate:leader:child:{'a' * 32}"),
        ),
        subagent_id="a" * 32,
        agent_mode="standard",
        persona=None,
        status="running",
    )
    context = _delegate_runtime_context(
        config,
        paths,
        execution_identity=_identity(),
        agent_name="child",
        hook_registry=view.hooks,
    )
    observation = ChildRunObservation(child, None, tool_context=context)
    note = SteeringNote(
        seq=1,
        message="Focus on the rollout plan.",
        caller_agent_name="leader",
        created_at="2026-12-27T00:00:00+00:00",
        approved_requested_model="default",
        approved_resolved_model="default",
    )

    with tool_runtime_context(context):
        delivered = await recheck_steering_models(observation, (note,))

    assert delivered == (note,)


@pytest.mark.asyncio
async def test_a_model_changed_during_steer_policy_wait_is_rechecked_before_delivery(tmp_path: Path) -> None:
    """The note keeps the model pair checked before an awaited hook, not a newer pair read at enqueue time."""
    paths: RuntimePaths = _runtime_paths(tmp_path)
    config = _make_config(
        {
            "leader": AgentConfig(display_name="Leader", delegate_to=["child"]),
            "child": AgentConfig(display_name="Child"),
        },
    )
    config.models["other"] = ModelConfig(provider="openai", id="other-model")
    entered, release = asyncio.Event(), asyncio.Event()
    checked_models: list[str | None] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def hold_old_and_deny_new(ctx: DelegationBeforeDispatchContext) -> None:
        checked_models.append(ctx.resolved_model)
        if ctx.resolved_model == "default":
            entered.set()
            await release.wait()
        else:
            ctx.deny("The new model may not receive steering.")

    view = publish_hook_plugin(config, paths, "policy-plugin", [hold_old_and_deny_new])
    context = _delegate_runtime_context(
        config,
        paths,
        execution_identity=_identity(),
        agent_name="leader",
        hook_registry=view.hooks,
    )
    tools = DelegateTools(
        "leader",
        paths,
        config,
        agent_workspace_root_path(paths.storage_root, "leader"),
        execution_identity=_identity(),
        delegation_executor=default_delegation_executor(),
    )
    child = DelegationChild(
        delegation_id="d" * 32,
        parent_tool_call_id="call",
        caller_agent_name="leader",
        child_agent_name="child",
        task="Write the report.",
        session_id=f"delegate:leader:child:{'a' * 32}",
        run_id="e" * 32,
        model_name="default",
        requested_model_name="default",
        depth=1,
        execution_identity=serialize_tool_execution_identity(
            replace(_identity(), agent_name="child", session_id=f"delegate:leader:child:{'a' * 32}"),
        ),
        subagent_id="a" * 32,
        agent_mode="standard",
        persona=None,
        status="running",
    )
    with (
        tool_runtime_context(context),
        steering_channel(
            storage_root=paths.storage_root,
            subagent_id=child.subagent_id,
            job_id="job",
            child_agent_name="child",
            caller_agent_name="leader",
            owner=context.execution_identity,
            caller_depth=0,
            storage_bindings={},
            title="Report",
            peers=lambda _prefix: (),
            model_provider=lambda: child.requested_model_name,
            resolved_model_provider=lambda: child.model_name,
        ) as channel,
    ):
        pending = asyncio.create_task(tools._enqueue_steering(channel, "Focus on rollout."))
        await entered.wait()
        child.requested_model_name = child.model_name = "other"
        release.set()
        assert "queued" in str(await pending).lower()
        note = channel.drain()[0]
        assert (note.approved_requested_model, note.approved_resolved_model) == ("default", "default")
        child_context = replace(context, agent_name="child")
        delivered = await recheck_steering_models(
            ChildRunObservation(child, None, tool_context=child_context),
            (note,),
        )

    assert delivered == ()
    assert checked_models == ["default", "other"]


@pytest.mark.asyncio
async def test_stale_steering_without_tool_context_uses_the_job_dispatch_context(tmp_path: Path) -> None:
    """A job-backed child rechecks a stale note from its saved dispatch inputs before any tool context exists."""
    paths: RuntimePaths = _runtime_paths(tmp_path)
    _, config, _ = _tools(tmp_path)
    config.models["other"] = ModelConfig(provider="openai", id="other-model")
    checked: list[str | None] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def deny_other(ctx: DelegationBeforeDispatchContext) -> None:
        checked.append(ctx.resolved_model)
        if ctx.resolved_model == "other":
            ctx.deny("The new model may not receive steering.")

    view = publish_hook_plugin(config, paths, "policy-plugin", [deny_other])
    context = _delegate_runtime_context(
        config,
        paths,
        execution_identity=_identity(),
        agent_name="child",
        hook_registry=view.hooks,
    )
    child = DelegationChild(
        delegation_id="d" * 32,
        parent_tool_call_id="call",
        caller_agent_name="leader",
        child_agent_name="child",
        task="Write the report.",
        session_id=f"delegate:leader:child:{'a' * 32}",
        run_id="e" * 32,
        model_name="other",
        requested_model_name="other",
        depth=1,
        execution_identity=serialize_tool_execution_identity(
            replace(_identity(), agent_name="child", session_id=f"delegate:leader:child:{'a' * 32}"),
        ),
        subagent_id="a" * 32,
        agent_mode="standard",
        persona=None,
        status="running",
    )
    note = SteeringNote(
        seq=1,
        message="Focus on rollout.",
        caller_agent_name="leader",
        created_at="2026-12-27T00:00:00+00:00",
        approved_requested_model="default",
        approved_resolved_model="default",
        caller_depth=0,
    )

    with tool_runtime_context(context):
        delivered = await recheck_steering_models(
            ChildRunObservation(
                child,
                None,
                dispatch_snapshot=DispatchRouteSnapshot.capture(config, paths),
                runtime_paths=paths,
            ),
            (note,),
        )

    assert delivered == ()
    assert checked == ["other"]


@pytest.mark.asyncio
async def test_steering_recheck_preserves_the_checked_caller_depth(tmp_path: Path) -> None:
    """A model change must not turn top-level parent steering into a nested-depth policy dispatch."""
    paths: RuntimePaths = _runtime_paths(tmp_path)
    _, config, _ = _tools(tmp_path)
    config.models["other"] = ModelConfig(provider="openai", id="other-model")
    depths: list[int] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def capture_depth(ctx: DelegationBeforeDispatchContext) -> None:
        depths.append(ctx.depth)
        if ctx.depth > 0:
            ctx.deny("Nested steering is denied.")

    view = publish_hook_plugin(config, paths, "policy-plugin", [capture_depth])
    child = DelegationChild(
        delegation_id="d" * 32,
        parent_tool_call_id="call",
        caller_agent_name="leader",
        child_agent_name="child",
        task="Write the report.",
        session_id=f"delegate:leader:child:{'a' * 32}",
        run_id="e" * 32,
        model_name="other",
        requested_model_name="other",
        depth=1,
        execution_identity=serialize_tool_execution_identity(
            replace(_identity(), agent_name="child", session_id=f"delegate:leader:child:{'a' * 32}"),
        ),
        subagent_id="a" * 32,
        agent_mode="standard",
        persona=None,
        status="running",
    )
    context = _delegate_runtime_context(
        config,
        paths,
        execution_identity=_identity(),
        agent_name="child",
        hook_registry=view.hooks,
    )
    note = SteeringNote(
        seq=1,
        message="Focus on rollout.",
        caller_agent_name="leader",
        created_at="2026-12-27T00:00:00+00:00",
        approved_requested_model="default",
        approved_resolved_model="default",
        caller_depth=0,
    )

    with tool_runtime_context(context):
        delivered = await recheck_steering_models(ChildRunObservation(child, None, tool_context=context), (note,))

    assert delivered == (note,)
    assert depths == [0]


@pytest.mark.asyncio
async def test_allowed_named_child_dispatches_once_with_its_own_model_fence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An allowed start crosses the policy boundary once, even when caller and child fences do not overlap."""
    tools, config, paths = _tools(tmp_path)
    config.memory.backend = "none"
    config.models["cloud"] = ModelConfig(provider="openai", id="cloud")
    config.agents["leader"].allowed_models = ["default"]
    config.agents["child"].model = "cloud"
    config.agents["child"].allowed_models = ["cloud"]
    entity_ids(config, paths)
    child = ScriptedModel([answer("Plan complete")])
    monkeypatch.setattr(registry, "_build_adapter", lambda _model, *_args, **_kwargs: child)
    seen: list[tuple[str, str | None, str]] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def observe(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append((ctx.operation, ctx.resolved_model, ctx.task))

    view = publish_hook_plugin(config, paths, "observe-delegation", [observe])
    context = replace(_context_for(config, paths), hooks=HookBindings(registry=view.hooks))
    with tool_runtime_context(context), agent_ai_policy_scope(config, "leader"):
        result = await tools.run_subagent(agent_name="child", task="Plan the rollout")

    assert "Plan complete" in str(result)
    assert len(child.requests) == 1
    assert seen == [("start", "cloud", "Plan the rollout")]


@pytest.mark.asyncio
async def test_child_initial_route_without_a_destination_dispatches_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a reload, starting an admitted route does not ask policy again for a mocked default provider."""
    tools, config, paths = _tools(tmp_path)
    del config.models["default"]
    config.memory.backend = "none"
    entity_ids(config, paths)
    child = ScriptedModel([answer("Plan complete")])
    install_model_providers(monkeypatch, {"default": child})
    seen: list[str | None] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def observe(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append(ctx.resolved_model)

    view = publish_hook_plugin(config, paths, "observe-delegation", [observe])
    context = replace(_context_for(config, paths), hooks=HookBindings(registry=view.hooks))
    with tool_runtime_context(context):
        result = await tools.run_subagent(agent_name="child", task="Plan the rollout")

    assert "Plan complete" in str(result)
    assert len(child.requests) == 1
    assert seen == ["default"]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["pending", "turn"])
async def test_mailbox_refusal_does_not_emit_dispatch_policy(tmp_path: Path, limit: str) -> None:
    """A deterministic capacity or per-turn refusal does not call the policy hook."""
    tools, config, paths = _tools(tmp_path)
    seen: list[str] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def observe(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append(ctx.task)

    view = publish_hook_plugin(config, paths, "observe-mailbox", [observe])
    context = replace(_context_for(config, paths), hooks=HookBindings(registry=view.hooks))
    subagent_id = "a" * 32
    with (
        tool_runtime_context(context),
        steering_channel(
            storage_root=paths.storage_root,
            subagent_id=subagent_id,
            job_id=subagent_id,
            child_agent_name="child",
            caller_agent_name="leader",
            owner=context.execution_identity,
            caller_depth=0,
            storage_bindings={},
            title="Report",
            peers=lambda _prefix: (),
        ) as channel,
    ):
        for _ in range(MAX_PENDING_STEERS if limit == "pending" else MAX_TOTAL_STEERS_PER_TURN):
            assert isinstance(channel.enqueue("Already approved"), SteeringReceipt)
            if limit == "turn":
                channel.drain()
        result = await tools.steer_subagent(subagent_id=subagent_id, message="Cannot fit")
    assert ("pending" if limit == "pending" else "limit") in result
    assert seen == []


def _route_config() -> Config:
    config = delegating_config(child_tools=["thread_model"])
    config.models["local"] = ModelConfig(provider="ollama", id="delegation-policy-local")
    config.models["cloud"] = ModelConfig(provider="openai", id="delegation-policy-cloud")
    config.agents["code"].model = "local"
    config.agents["code"].allowed_models = ["local", "cloud"]
    config.agents["leader"].allowed_subagent_models = ["local", "cloud"]
    return config


async def _unavailable() -> None:
    message = "Local is unavailable"
    raise AuthenticationFailed(message, provider="local", retry_after_seconds=120)


@pytest.mark.asyncio
@pytest.mark.parametrize("denied", [False, True])
async def test_provider_failover_checks_dispatch_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    denied: bool,
) -> None:
    """Provider fallback cannot receive the brief before approval and does not recheck after approval."""
    config = _route_config()
    config.models["local"].fallbacks = ["cloud"]
    paths = _runtime_paths(tmp_path)
    owner = replace(_JOB_IDENTITY, thread_id="$thread", resolved_thread_id="$thread")
    tools = DelegateTools(
        "leader",
        paths,
        config,
        agent_workspace_root_path(paths.storage_root, "leader"),
        execution_identity=owner,
        delegation_executor=default_delegation_executor(),
    )
    local = ScriptedModel([[Await(_unavailable)]])
    cloud = ScriptedModel([] if denied else [calls(tool_call("unavailable_tool", "first")), answer("Cloud finished")])
    providers = {config.models["local"].id: local, config.models["cloud"].id: cloud}
    monkeypatch.setattr(registry, "_build_adapter", lambda model, *_args, **_kwargs: providers[model.id])
    seen: list[tuple[str, str | None, str | None, str]] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def inspect_route(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append((ctx.operation, ctx.requested_model, ctx.resolved_model, ctx.task))
        if denied and ctx.resolved_model == "cloud":
            ctx.deny("Cloud cannot receive this task.")

    view = publish_hook_plugin(config, paths, "route-policy", [inspect_route])
    context = _delegate_runtime_context(config, paths, execution_identity=owner, hook_registry=view.hooks)
    with tool_runtime_context(context):
        result = await tools.run_subagent(agent_name="code", task="Plan the rollout", model="local")

    assert len(local.requests) == 1
    assert seen == [("start", "local", "local", "Plan the rollout"), ("start", "local", "cloud", "Plan the rollout")], (
        result
    )
    if denied:
        assert not cloud.requests
        assert "Local is unavailable" in str(result)
    else:
        assert "Cloud finished" in str(result)
        assert len(cloud.requests) == 2
        assert all(any("Plan the rollout" in str(m.content) for m in request.messages) for request in cloud.requests)


@pytest.mark.asyncio
@pytest.mark.parametrize("route_change", ["failover", "switch"])
@pytest.mark.parametrize(
    ("edit", "policy"),
    [
        ("api_key", None),
        ("extra_kwargs", None),
        ("id", None),
        ("provider", "retained"),
        ("id", "added"),
        ("id", "removed"),
        ("id", "awaiting"),
    ],
)
async def test_child_route_drift_requires_dispatch_policy(  # noqa: C901, PLR0915 - exercise both route changes against the same reloads.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route_change: str,
    edit: str,
    policy: str | None,
) -> None:
    """An alias edit is harmless without a hook, but a hook must only approve the actual adapter."""
    config = _route_config()
    config.models["local"].id = f"delegation-reload-{route_change}-{edit}-{policy}"
    if route_change == "failover":
        config.models["local"].fallbacks = ["cloud"]
    live = config
    paths = _runtime_paths(tmp_path)
    owner = replace(_JOB_IDENTITY, thread_id="$thread", resolved_thread_id="$thread")
    task = "Plan the rollout"
    seen: list[str] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def inspect_route(ctx: DelegationBeforeDispatchContext) -> None:
        assert ctx.resolved_model is not None
        seen.append(ctx.resolved_model)
        if edit == "provider" and ctx.config.models[ctx.resolved_model].provider != "ollama":
            ctx.deny("Keep the brief on Ollama.")
        if policy == "awaiting" and ctx.resolved_model == "cloud":
            await asyncio.sleep(0)
            reload_alias()

    def reload_alias() -> None:
        nonlocal live
        live = config.model_copy(deep=True)
        updates = {
            "api_key": "new-test-key",
            "extra_kwargs": {"temperature": 0.8},
            "id": "edited",
            "provider": "ollama",
        }
        live.models["cloud"] = live.models["cloud"].model_copy(update={edit: updates[edit]})
        if policy == "added":
            publish_hook_plugin(live, paths, "route-policy", [inspect_route])
        else:
            if policy == "removed":
                live.plugins = []
            publish_test_plugins(live, paths)

    async def reload_while_local_is_running() -> None:
        if policy != "awaiting":
            reload_alias()
        if route_change == "failover":
            await _unavailable()

    first = [Await(reload_while_local_is_running)]
    local = ScriptedModel(
        [first]
        if route_change == "failover"
        else [
            [
                *first,
                *calls(tool_call("thread_model", "switch", action="switch", model_name="cloud", when="after-toolcall")),
            ],
            answer("Local finished"),
        ],
    )
    cloud = ScriptedModel([answer("Cloud received the brief")])
    providers = {config.models["local"].id: local, config.models["cloud"].id: cloud}
    monkeypatch.setattr(registry, "_build_adapter", lambda model, *_args, **_kwargs: providers[model.id])
    view = (
        publish_test_plugins(config, paths)
        if policy in (None, "added")
        else publish_hook_plugin(config, paths, "route-policy", [inspect_route])
    )
    context = replace(
        _delegate_runtime_context(config, paths, execution_identity=owner, hook_registry=view.hooks),
        config_provider=lambda: live,
    )
    tools = DelegateTools(
        "leader",
        paths,
        config,
        agent_workspace_root_path(paths.storage_root, "leader"),
        execution_identity=owner,
        delegation_executor=default_delegation_executor(),
    )
    with tool_runtime_context(context):
        result = await tools.run_subagent(agent_name="code", task=task, model="local")

    assert seen == {None: [], "added": [], "awaiting": ["local", "cloud"]}.get(policy, ["local"])
    assert len(cloud.requests) == (1 if policy is None else 0)
    expected = "Local is unavailable" if route_change == "failover" else "Local finished"
    assert ("Cloud received the brief" if policy is None else expected) in str(result)
    if route_change == "failover":
        assert len(local.requests) == 1
        return
    active = resolve_thread_model_override(paths, "$thread", config=live).active
    assert active.get("code") == ("cloud" if policy is None else None)
    request = cloud.requests[-1] if policy is None else local.requests[-1]
    tool_result = next(message for message in request.messages if message.tool_call_id == "switch")
    payload = json.loads(str(tool_result.content))
    assert payload["status"] == ("ok" if policy is None else "error")
    if policy is not None:
        assert payload["message"] == "Model `cloud` changed during this delegated turn."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "api-key-without-hook",
        "temperature-without-hook",
        "id-without-hook",
        "reload-before-steer",
        "reload-after-steer",
        "remove-hook-before-steer",
        "add-hook-before-steer",
        "approval-denied",
        "approval-allowed",
    ],
)
async def test_parent_steering_cannot_cross_a_repointed_alias_without_authorization(  # noqa: C901, PLR0915 - exercise the full approval and delivery boundary.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """A new parent note cannot reach a stale adapter, and approval cannot replay notes onto an unauthorized one."""
    running = not change.startswith("approval-")
    no_hook = change.endswith("-without-hook")
    refused = change in {"reload-before-steer", "remove-hook-before-steer", "add-hook-before-steer"}
    config = delegating_config(
        child_tools=["report"],
        rules=[ApprovalRuleConfig(match="write_report", action="require_approval")],
    )
    config.agents["code"].model = "child-route"
    old_provider, new_provider = ("openai", "ollama") if running else ("ollama", "openai")
    config.models["child-route"] = ModelConfig(provider=old_provider, id="child-before-reload")
    live = config
    conversation = _Conversation(tmp_path, monkeypatch, config=config)
    entered, release = asyncio.Event(), asyncio.Event()
    steers = ("Include the release timeline.", "Also include the backup plan.")
    peer = "Peer-only suggestion."
    seen: list[tuple[str, str]] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def steering_policy(ctx: DelegationBeforeDispatchContext) -> None:
        if ctx.operation == "steer":
            provider = ctx.config.models["child-route"].provider
            seen.append((provider, ctx.task))
            if provider == "openai" and change == "approval-denied" and ctx.task == steers[-1]:
                ctx.deny("Keep the backup plan local.")

    async def wait_for_parent() -> None:
        entered.set()
        await release.wait()

    def reload_alias() -> Config:
        updated = config.model_copy(deep=True)
        edits = {
            "api-key-without-hook": {"api_key": "replacement-test-key"},
            "temperature-without-hook": {"extra_kwargs": {"temperature": 0.8}},
            "id-without-hook": {"id": "child-after-reload"},
        }
        updated.models["child-route"] = updated.models["child-route"].model_copy(
            update=edits.get(change, {"provider": new_provider, "id": "child-after-reload"}),
        )
        if change == "add-hook-before-steer":
            publish_hook_plugin(updated, conversation.paths, "steering-policy", [steering_policy])
        else:
            if change == "remove-hook-before-steer":
                updated.plugins = []
            publish_test_plugins(updated, conversation.paths)
        return updated

    first = ScriptedModel(
        [
            [Await(wait_for_parent), *calls(tool_call("missing_tool", "hold"))],
            answer("Finished.") if running else calls(tool_call("write_report", "gated")),
        ],
    )
    resumed = ScriptedModel([answer("Finished after approval.")])
    providers = {"child-route": first}
    with registered_report_tool() as reports:
        await conversation.open()
        install_model_providers(monkeypatch, providers)
        view = (
            publish_test_plugins(config, conversation.paths)
            if no_hook or change == "add-hook-before-steer"
            else publish_hook_plugin(config, conversation.paths, "steering-policy", [steering_policy])
        )
        context = replace(
            _delegate_runtime_context(
                config,
                conversation.paths,
                execution_identity=_JOB_IDENTITY,
                hook_registry=view.hooks,
            ),
            config_provider=lambda: live,
        )
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), conversation.runtime.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        leader = DelegatingLeader(config, conversation.paths, _JOB_IDENTITY, conversation.agents)
        tools = DelegateTools(
            "leader",
            conversation.paths,
            config,
            agent_workspace_root_path(conversation.paths.storage_root, "leader"),
            execution_identity=_JOB_IDENTITY,
            delegation_executor=default_delegation_executor(),
        )
        try:
            async with asyncio.timeout(JOB_TEST_TIMEOUT):
                with tool_runtime_context(context):
                    parent = await leader.reply(
                        calls(
                            tool_call(
                                "run_subagent",
                                "start",
                                agent_name="code",
                                task="Plan the rollout",
                                background_after=0,
                            ),
                        ),
                        answer("Parent free."),
                    )
                    handle, _ = json.JSONDecoder().raw_decode(str(answer_of(parent, "start").content))
                    await entered.wait()
                    if refused or no_hook:
                        live = reload_alias()
                    for text in steers:
                        receipt = await tools.steer_subagent(subagent_id=handle["subagent_id"], message=text)
                        if refused:
                            assert receipt.startswith("Cannot steer:")
                            assert "changed during this delegated turn" in receipt
                        else:
                            assert json.loads(receipt)["status"] == "queued"
                    channel = find_steering_channel(conversation.paths.storage_root, handle["subagent_id"])
                    assert channel is not None
                    assert tuple(note.message for note in channel.peek()) == (() if refused else steers)
                    if change == "reload-after-steer":
                        live = reload_alias()
                    assert isinstance(
                        channel.enqueue(peer, sender=replace(channel, subagent_id="b" * 32)),
                        SteeringReceipt,
                    )
                    release.set()
                    if not running:
                        await cards.posted.wait()
                        if change == "approval-denied":
                            # The paused request itself must be enough, even without the separate tool-state ledger.
                            state = subagent_sessions_dir(conversation.paths) / f"{handle['subagent_id']}.json"
                            payload = json.loads(state.read_text())
                            payload.pop("delivered_parent_steering", None)
                            write_json_file_durable(state, payload)
                        live = reload_alias()
                        providers["child-route"] = resumed
                        cards.decision.set_result(BackgroundApprovalDecision("approved", None))
                    status = "failed" if change == "approval-denied" else "completed"
                    await wait_for_status(conversation.runtime, handle["job_id"], status)
                    job = await conversation.job(handle["job_id"])
                    payload = await read_result_payload(conversation.runtime, job)
                    assert isinstance(payload.value, str)
                    facts = json.loads(payload.value)["runtime"]
                    assert facts.get("undelivered_steers", 0) == (len(steers) if change == "reload-after-steer" else 0)
        finally:
            release.set()
            if not cards.decision.done():
                cards.decision.cancel()
            await conversation.close()

    assert len(first.requests) == 2
    assert (reports.written, len(resumed.requests)) == ((["written"], 1) if change == "approval-allowed" else ([], 0))
    checked_providers = ("openai",) if change == "reload-after-steer" else () if running else ("ollama", "openai")
    assert seen == [(provider, task) for provider in checked_providers for task in steers]
    for text in steers:
        assert any(text in str(m.content) for m in first.requests[-1].messages) == (not running or no_hook)
    assert all(any(text in str(m.content) for m in req.messages) for req in resumed.requests for text in steers)
    assert any(peer in str(m.content) for m in first.requests[-1].messages)
    [audit] = list(tmp_path.glob("agents/code/workspace/.mindroom/delegations/*/*/events.jsonl"))
    events = [json.loads(line) for line in audit.read_text().splitlines()]
    assert [e["data"]["delivered"] for e in events if e["kind"] == "parent_steering"] == (
        [] if refused else [not running or no_hook] * len(steers)
    )
    if not running:
        job = conversation.runtime.retained_job(handle["job_id"])
        assert job is not None
        child_run = await read_child_run(delegation_child(job), live, conversation.paths)
        assert child_run is not None
        assert child_run.status is (RunStatus.error if change == "approval-denied" else RunStatus.completed)
        if change == "approval-denied":
            assert job.result is not None
            assert "Keep the backup plan local." in job.result


@pytest.mark.asyncio
@pytest.mark.parametrize("denied_content", ["task", "steer", None])
async def test_child_model_switch_checks_task_and_delivered_steering(  # noqa: PLR0915 - cover admission, delivery and the switch together.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    denied_content: str | None,
) -> None:
    """Only an approved route may receive the task and delivered notes; peers are outside the hook."""
    config = _route_config()
    conversation = _Conversation(tmp_path, monkeypatch, config=config)
    entered, release = asyncio.Event(), asyncio.Event()
    owner = replace(_JOB_IDENTITY, thread_id="$thread", resolved_thread_id="$thread")
    task, steer, peer = "Plan the rollout", "Add the release timeline", "Peer note"
    seen: list[tuple[str, str | None, str | None, str]] = []

    async def wait_for_steering() -> None:
        entered.set()
        await release.wait()

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def inspect_route(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append((ctx.operation, ctx.requested_model, ctx.resolved_model, ctx.task))
        if ctx.resolved_model == "cloud" and ctx.task == {"task": task, "steer": steer}.get(denied_content or ""):
            ctx.deny("Cloud cannot receive this content.")

    local = ScriptedModel(
        [
            [Await(wait_for_steering), *calls(tool_call("missing_tool", "hold"))],
            calls(tool_call("thread_model", "switch", action="switch", model_name="cloud", when="after-toolcall")),
            *([answer("Local finished")] if denied_content else []),
        ],
    )
    cloud = ScriptedModel([] if denied_content else [answer("Cloud finished")])
    await conversation.open()
    install_model_providers(monkeypatch, {"local": local, "cloud": cloud})
    publish_hook_plugin(config, conversation.paths, "route-policy", [inspect_route])
    try:
        async with asyncio.timeout(JOB_TEST_TIMEOUT):
            started = await conversation.reply(
                calls(tool_call("run_subagent", "start", agent_name="code", task=task, background_after=0)),
                answer("Parent free"),
                owner=owner,
            )
            handle, _ = json.JSONDecoder().raw_decode(str(answer_of(started, "start").content))
            await entered.wait()
            if denied_content != "task":
                steered = await conversation.reply(
                    calls(tool_call("steer_subagent", "steer", subagent_id=handle["subagent_id"], message=steer)),
                    answer("Parent steered"),
                    owner=owner,
                )
                assert json.loads(str(answer_of(steered, "steer").content))["status"] == "queued"
            channel = find_steering_channel(conversation.paths.storage_root, handle["subagent_id"])
            assert channel is not None
            sender = replace(channel, subagent_id="b" * 32, child_agent_name="peer")
            assert isinstance(channel.enqueue(peer, sender=sender), SteeringReceipt)
            release.set()
            await wait_for_status(conversation.runtime, handle["job_id"], "completed")
    finally:
        release.set()
        await conversation.close()

    expected = [("start", "local", "local", task)]
    if denied_content != "task":
        expected.append(("steer", "local", "local", steer))
        assert any(steer in str(m.content) for m in local.requests[1].messages)
    expected.append(("start", "cloud", "cloud", task))
    if denied_content != "task":
        expected.append(("steer", "cloud", "cloud", steer))
    assert seen == expected
    assert any(peer in str(m.content) for m in local.requests[1].messages)
    override = resolve_thread_model_override(conversation.paths, "$thread", config=config).active
    if denied_content:
        assert not cloud.requests
        assert not override
        result = next(m for m in local.requests[-1].messages if m.tool_call_id == "switch")
        payload = json.loads(str(result.content))
        assert (payload["status"], payload["message"]) == ("error", "Cloud cannot receive this content.")
    else:
        assert override["code"] == "cloud"
        [request] = cloud.requests
        for text in (task, steer, peer):
            assert any(text in str(m.content) for m in request.messages)


@pytest.mark.asyncio
async def test_approved_failover_rechecks_new_parent_steering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cooldown route approved for the task cannot receive subsequently delivered steering without a check."""
    config = _route_config()
    config.models["local"].id = "delegation-steering-local"
    config.models["local"].fallbacks = ["cloud"]
    conversation = _Conversation(tmp_path, monkeypatch, config=config)
    owner = replace(_JOB_IDENTITY, thread_id="$thread", resolved_thread_id="$thread")
    entered, release = asyncio.Event(), asyncio.Event()
    task, steer = "Plan the rollout", "Add the release timeline"
    seen: list[tuple[str, str | None, str]] = []

    async def wait_for_steering() -> None:
        entered.set()
        await release.wait()

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def inspect_route(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append((ctx.operation, ctx.resolved_model, ctx.task))
        if ctx.operation == "steer" and ctx.resolved_model == "cloud":
            ctx.deny("Keep steering local.")

    local = ScriptedModel([[Await(_unavailable)], answer("Local finished")])
    cloud = ScriptedModel([[Await(wait_for_steering), *calls(tool_call("missing_tool", "hold"))]])
    providers = {config.models["local"].id: local, config.models["cloud"].id: cloud}
    build_model = registry.build_model_provider
    await conversation.open()
    scripted_leader = registry.build_model_provider

    def build_for_route(config: Config, paths: RuntimePaths, name: str = "default", **kwargs: Any) -> ModelProvider:  # noqa: ANN401 - Forward provider kwargs.
        build = build_model if name in ("local", "cloud") else scripted_leader
        return build(config, paths, name, **kwargs)

    monkeypatch.setattr(registry, "build_model_provider", build_for_route)
    monkeypatch.setattr(registry, "_build_adapter", lambda model, *_args, **_kwargs: providers[model.id])
    publish_hook_plugin(config, conversation.paths, "route-policy", [inspect_route])
    try:
        async with asyncio.timeout(JOB_TEST_TIMEOUT):
            started = await conversation.reply(
                calls(tool_call("run_subagent", "start", agent_name="code", task=task, background_after=0)),
                answer("Parent free"),
                owner=owner,
            )
            handle, _ = json.JSONDecoder().raw_decode(str(answer_of(started, "start").content))
            await entered.wait()
            steered = await conversation.reply(
                calls(tool_call("steer_subagent", "steer", subagent_id=handle["subagent_id"], message=steer)),
                answer("Parent steered"),
                owner=owner,
            )
            assert json.loads(str(answer_of(steered, "steer").content))["status"] == "queued"
            release.set()
            await wait_for_status(conversation.runtime, handle["job_id"], "completed")
    finally:
        release.set()
        await conversation.close()

    assert seen == [
        ("start", "local", task),
        ("start", "cloud", task),
        ("steer", "local", steer),
        ("steer", "cloud", steer),
    ]
    assert len(cloud.requests) == 1
    assert len(local.requests) == 2
    assert any(steer in str(m.content) for m in local.requests[-1].messages)
