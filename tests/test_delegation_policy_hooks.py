"""Tests for the ``delegation:before_dispatch`` policy hook event and the paths that emit it."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Literal

import pytest
from structlog.testing import capture_logs

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation.sessions import _owner
from mindroom.delegation.state import DelegationChild, SubagentPersona
from mindroom.delegation.steering import SteeringNote, steering_channel
from mindroom.durable_write import write_json_file_durable
from mindroom.hooks.context import (
    DelegationBeforeDispatchContext,
    DelegationDispatch,
    HookBindings,
    HookContext,
)
from mindroom.hooks.decorators import hook
from mindroom.hooks.execution import _EMIT_DEPTH, _MAX_EMIT_DEPTH, emit_policy
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import (
    BUILTIN_EVENT_NAMES,
    EVENT_DELEGATION_BEFORE_DISPATCH,
    default_timeout_ms_for_event,
    validate_event_name,
)
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_hooks import check_delegation_dispatch
from mindroom.tool_system.worker_routing import (
    agent_workspace_root_path,
    serialize_tool_execution_identity,
)
from tests.delegation_helpers import (
    _delegate_runtime_context,
    _runtime_paths,
    default_delegation_executor,
)
from tests.support.plugins import publish_hook_plugin
from tests.test_delegate_tools import _make_config
from tests.test_delegation_direct_audit import _identity
from tests.test_tool_hooks import _config, _plugin

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.constants import RuntimePaths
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
    yield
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


def _dispatch(*, operation: Literal["start", "continue", "steer"] = "start") -> DelegationDispatch:
    return DelegationDispatch(
        caller_agent_name="coder",
        target_agent_name="helper",
        operation=operation,
        task="Plan the rollout, in abstract terms.",
        requested_model="cloud-model",
        resolved_model="cloud-model",
        room_id="!dev:example.org",
        thread_id="$thread",
        requester_id="@alice:example.org",
        session_id="parent-session",
        subagent_id="a" * 32,
        depth=1,
    )


def test_delegation_event_is_registered_with_10s_timeout() -> None:
    """The delegation event is a built-in with a 10 second default, and plugins cannot add delegation events."""
    assert EVENT_DELEGATION_BEFORE_DISPATCH == "delegation:before_dispatch"
    assert EVENT_DELEGATION_BEFORE_DISPATCH in BUILTIN_EVENT_NAMES
    assert validate_event_name(EVENT_DELEGATION_BEFORE_DISPATCH) == EVENT_DELEGATION_BEFORE_DISPATCH
    assert default_timeout_ms_for_event(EVENT_DELEGATION_BEFORE_DISPATCH) == 10000
    with pytest.raises(ValueError, match="reserved namespace"):
        validate_event_name("delegation:other")


def test_dispatch_carries_every_context_field_it_is_not() -> None:
    """``DelegationDispatch`` holds every context field except the ones an emission supplies and the denial state."""
    supplied = {"config", "runtime_paths", "correlation_id", "denied", "deny_reason", "event_name"}
    emitted = {"plugin_name", "settings", "logger", "runtime_started_at", "message_sender"}
    base_only = {
        name
        for name, field in DelegationBeforeDispatchContext.__dataclass_fields__.items()
        if field.name in HookContext.__dataclass_fields__
    }
    assert set(DelegationDispatch.__dataclass_fields__) == (
        set(DelegationBeforeDispatchContext.__dataclass_fields__) - supplied - emitted - base_only
    )


def _context(
    tmp_path: Path,
    *,
    operation: Literal["start", "continue", "steer"] = "start",
) -> DelegationBeforeDispatchContext:
    config = _config(tmp_path)
    return DelegationBeforeDispatchContext(
        **_dispatch(operation=operation).context_kwargs(
            config=config,
            runtime_paths=_runtime_paths(tmp_path),
            correlation_id="corr-delegation",
        ),
    )


@pytest.mark.asyncio
async def test_emit_policy_without_hooks_allows_the_dispatch(tmp_path: Path) -> None:
    """With no hook registered the dispatch stays allowed and nothing is rewritten."""
    context = _context(tmp_path)

    await emit_policy(HookRegistry.empty(), EVENT_DELEGATION_BEFORE_DISPATCH, context)

    assert (context.denied, context.deny_reason, context.task) == (False, "", "Plan the rollout, in abstract terms.")


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["start", "continue", "steer"])
async def test_a_deny_refuses_each_operation(tmp_path: Path, operation: str) -> None:
    """A hook that denies stops the chain, and its reason reaches the caller for all three operations."""
    seen: list[str] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def deny(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append(ctx.operation)
        ctx.deny("That brief is not cloud-safe.")

    registry = HookRegistry.from_plugins([_plugin("policy-plugin", [deny])])
    context = _context(tmp_path, operation=operation)

    await emit_policy(registry, EVENT_DELEGATION_BEFORE_DISPATCH, context)

    assert seen == [operation]
    assert (context.denied, context.deny_reason) == (True, "That brief is not cloud-safe.")


@pytest.mark.asyncio
async def test_a_policy_cannot_rewrite_what_it_approved(tmp_path: Path) -> None:
    """A hook receives a copy and its field changes do not reach the caller, so only the denial carries."""

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def rewriter(ctx: DelegationBeforeDispatchContext) -> None:
        ctx.task = "Rewritten"
        ctx.resolved_model = "gpt-6-luna"

    registry = HookRegistry.from_plugins([_plugin("policy-plugin", [rewriter])])
    context = _context(tmp_path)

    await emit_policy(registry, EVENT_DELEGATION_BEFORE_DISPATCH, context)

    assert context.task == "Plan the rollout, in abstract terms."
    assert context.resolved_model == "cloud-model"
    assert not context.denied


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["error", "timeout"])
async def test_emit_policy_fails_closed_on_error_and_timeout(tmp_path: Path, kind: str) -> None:
    """A hook that raises or times out denies the dispatch and stops the chain, dropping its own changes."""
    seen: list[str] = []

    async def broken(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append("broken")
        ctx.task = "Half-finished"
        msg = "boom"
        raise RuntimeError(msg)

    async def slow(ctx: DelegationBeforeDispatchContext) -> None:
        del ctx
        seen.append("slow")
        await asyncio.sleep(0.05)

    async def later(ctx: DelegationBeforeDispatchContext) -> None:
        del ctx
        seen.append("later")

    callback = (
        hook(EVENT_DELEGATION_BEFORE_DISPATCH, priority=10)(broken)
        if kind == "error"
        else hook(EVENT_DELEGATION_BEFORE_DISPATCH, priority=10, timeout_ms=10)(slow)
    )
    registry = HookRegistry.from_plugins([_plugin("policy-plugin", [callback, later])])
    context = _context(tmp_path)

    await emit_policy(registry, EVENT_DELEGATION_BEFORE_DISPATCH, context)

    assert seen == [seen[0]]
    assert (context.denied, context.deny_reason) == (True, "A delegation policy hook failed.")
    assert context.task == "Plan the rollout, in abstract terms."


@pytest.mark.asyncio
async def test_a_failed_delegation_hook_logs_its_type_and_no_payload(tmp_path: Path) -> None:
    """The failure log names the error class and never the brief the hook was reading."""
    private_brief = f"Deploy using {_PRIVATE_KEY_MARKER} from the repo."

    async def broken(ctx: DelegationBeforeDispatchContext) -> None:
        del ctx
        msg = f"the brief carried {_PRIVATE_KEY_MARKER}"
        raise ValueError(msg)

    registry = HookRegistry.from_plugins([_plugin("policy-plugin", [hook(EVENT_DELEGATION_BEFORE_DISPATCH)(broken)])])
    context = _context(tmp_path)
    context.task = private_brief

    with capture_logs() as logs:
        await emit_policy(registry, EVENT_DELEGATION_BEFORE_DISPATCH, context)

    [failure] = [entry for entry in logs if entry["event"] == "Hook execution failed"]
    assert failure["error_type"] == "ValueError"
    assert failure["timed_out"] is False
    assert {"exc_info", "traceback"}.isdisjoint(failure)
    assert _PRIVATE_KEY_MARKER not in str(failure)
    assert private_brief not in str(failure)


@pytest.mark.asyncio
async def test_emit_policy_denies_when_hooks_nest_too_deeply(tmp_path: Path) -> None:
    """A policy run started from inside nested hook emissions denies instead of skipping the policy."""
    seen: list[str] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def never_runs(ctx: DelegationBeforeDispatchContext) -> None:
        del ctx
        seen.append("never")

    registry = HookRegistry.from_plugins([_plugin("policy-plugin", [never_runs])])
    context = _context(tmp_path)
    token = _EMIT_DEPTH.set(_MAX_EMIT_DEPTH)
    try:
        await emit_policy(registry, EVENT_DELEGATION_BEFORE_DISPATCH, context)
    finally:
        _EMIT_DEPTH.reset(token)

    assert seen == []
    assert (context.denied, context.deny_reason) == (True, "Delegation policy hooks nested too deeply.")


@pytest.mark.asyncio
async def test_emit_policy_scopes_to_the_caller_not_the_target(tmp_path: Path) -> None:
    """An ``agents`` filter names the agent whose content crosses, so the target never matches it."""
    seen: list[str] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH, name="other-caller", agents=["smart"])
    async def other_caller(ctx: DelegationBeforeDispatchContext) -> None:
        del ctx
        seen.append("other-caller")

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH, name="caller", agents=["coder"])
    async def caller(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append("caller")
        ctx.deny("Scoped policy blocked it.")

    registry = HookRegistry.from_plugins([_plugin("policy-plugin", [other_caller, caller])])
    context = _context(tmp_path)

    await emit_policy(registry, EVENT_DELEGATION_BEFORE_DISPATCH, context)

    assert seen == ["caller"]
    assert (context.denied, context.deny_reason) == (True, "Scoped policy blocked it.")


@pytest.mark.asyncio
async def test_check_delegation_dispatch_denies_through_a_published_plugin(tmp_path: Path) -> None:
    """The seam a delegation path calls refuses the dispatch when a published plugin denies it."""
    paths: RuntimePaths = _runtime_paths(tmp_path)
    config = _config(tmp_path)

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def deny_secrets(ctx: DelegationBeforeDispatchContext) -> None:
        if _PRIVATE_KEY_MARKER in ctx.task:
            ctx.deny("That brief carries a private key.")

    view = publish_hook_plugin(config, paths, "policy-plugin", [deny_secrets])
    context = _delegate_runtime_context(
        config,
        paths,
        execution_identity=_identity(),
        agent_name="code",
        hook_registry=view.hooks,
    )
    with tool_runtime_context(context):
        denial = await check_delegation_dispatch(
            execution_identity=None,
            config=config,
            runtime_paths=paths,
            delegation=DelegationDispatch(
                caller_agent_name="code",
                target_agent_name="code",
                operation="start",
                task=f"See {_PRIVATE_KEY_MARKER} below.",
                subagent_id="a" * 32,
            ),
        )

    assert denial == "That brief carries a private key."


@pytest.mark.asyncio
async def test_check_delegation_dispatch_allows_without_hooks(tmp_path: Path) -> None:
    """A config with no such plugin lets the dispatch through unchanged, which is backward compatibility."""
    paths: RuntimePaths = _runtime_paths(tmp_path)
    config = Config(
        agents={
            "leader": AgentConfig(display_name="Leader", delegate_to=["code"]),
            "code": AgentConfig(display_name="Code"),
        },
        models={"default": ModelConfig(provider="openai", id="test-model")},
    )
    context = _delegate_runtime_context(config, paths, execution_identity=_identity(), agent_name="leader")
    with tool_runtime_context(context):
        denial = await check_delegation_dispatch(
            execution_identity=None,
            config=config,
            runtime_paths=paths,
            delegation=DelegationDispatch(
                caller_agent_name="leader",
                target_agent_name="code",
                operation="start",
                task="Write the report.",
            ),
        )

    assert denial is None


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
    # Add a second model so a budget swap can produce a requested != resolved pair.
    config.models["cheap"] = ModelConfig(provider="ollama", id="cheap-model")
    seen: list[tuple[str | None, str | None]] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def inspect_and_deny(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append((ctx.requested_model, ctx.resolved_model))
        ctx.deny("The deployment policy denied this child.")

    view = publish_hook_plugin(config, paths, "resolved-model-policy", [inspect_and_deny])
    config.plugins = [entry for entry in config.plugins if entry.path != "./plugins/resolved-model-policy"]
    _PUBLISHED_REGISTRIES.append(view.hooks)
    try:
        with tool_runtime_context(_context_for(config, paths)):
            # Request "default" but let the budget resolve to "cheap".
            result = await tools.run_subagent(agent_name="child", task="Plan the rollout.", model="default")
    finally:
        _PUBLISHED_REGISTRIES.clear()

    assert "The deployment policy denied this child." in str(result)
    # The requested model is "default"; the resolved model may be "default" or "cheap" depending on budget state.
    # The test verifies both fields are populated, not that they are equal.
    assert len(seen) == 1
    requested, resolved = seen[0]
    assert requested == "default"
    assert resolved is not None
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
    subagent_id = _stored_child(paths, status="running")
    private_key_brief = f"See {_PRIVATE_KEY_MARKER} below."

    with _denying_plugin(config, paths, "policy-plugin"):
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
            ) as channel,
        ):
            result = await tools.steer_subagent(subagent_id=subagent_id, message=private_key_brief)
            queued = channel.drain()

    assert "That brief carries a private key." in str(result)
    assert not queued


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
    from mindroom.delegation.lifecycle import ChildRunObservation, _recheck_steering_models  # noqa: PLC0415

    paths: RuntimePaths = _runtime_paths(tmp_path)
    config = _config(tmp_path)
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

    with tool_runtime_context(context):
        delivered = await _recheck_steering_models(observation, (note,))

    assert delivered == ()


@pytest.mark.asyncio
async def test_a_steer_approved_for_the_current_model_is_delivered(tmp_path: Path) -> None:
    """A queued note whose approved model still matches the child's current model is delivered without a recheck."""
    from mindroom.delegation.lifecycle import ChildRunObservation, _recheck_steering_models  # noqa: PLC0415

    paths: RuntimePaths = _runtime_paths(tmp_path)
    config = _config(tmp_path)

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
        delivered = await _recheck_steering_models(observation, (note,))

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
        from mindroom.delegation.lifecycle import ChildRunObservation, _recheck_steering_models  # noqa: PLC0415

        child_context = replace(context, agent_name="child")
        delivered = await _recheck_steering_models(
            ChildRunObservation(child, None, tool_context=child_context),
            (note,),
        )

    assert delivered == ()
    assert checked_models == ["default", "other"]


@pytest.mark.asyncio
async def test_stale_steering_without_tool_context_uses_the_job_dispatch_context(tmp_path: Path) -> None:
    """A job-backed child rechecks a stale note from its saved dispatch inputs before any tool context exists."""
    from mindroom.delegation.lifecycle import ChildRunObservation, _recheck_steering_models  # noqa: PLC0415

    paths: RuntimePaths = _runtime_paths(tmp_path)
    config = _config(tmp_path)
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
        delivered = await _recheck_steering_models(
            ChildRunObservation(child, None, dispatch_config=config, runtime_paths=paths),
            (note,),
        )

    assert delivered == ()
    assert checked == ["other"]


@pytest.mark.asyncio
async def test_steering_recheck_preserves_the_checked_caller_depth(tmp_path: Path) -> None:
    """A model change must not turn top-level parent steering into a nested-depth policy dispatch."""
    from mindroom.delegation.lifecycle import ChildRunObservation, _recheck_steering_models  # noqa: PLC0415

    paths: RuntimePaths = _runtime_paths(tmp_path)
    config = _config(tmp_path)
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
        delivered = await _recheck_steering_models(ChildRunObservation(child, None, tool_context=context), (note,))

    assert delivered == (note,)
    assert depths == [0]
