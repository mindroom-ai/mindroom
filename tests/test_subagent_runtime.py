"""Durable background delegation completion delivery and lifecycle tests."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, replace
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
from structlog.testing import capture_logs

import mindroom.orchestration.tool_job_runtime as runtime_module
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.agents import create_agent
from mindroom.approval import manager as approval_manager
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.main import Config
from mindroom.config.models import BackgroundToolJobsConfig, ModelConfig, ToolConfigEntry
from mindroom.custom_tools.thread_model import ThreadModelTools
from mindroom.delegation import recovery as delegation_recovery
from mindroom.delegation.background import delegation_child
from mindroom.delegation.lifecycle import child_run_context, start_child_turn
from mindroom.delegation.state import RESTART_INTERRUPTION_REASON
from mindroom.event_journal.approval_calls import JOB_ENDED_REASON, BackgroundApprovalDecision, tool_job_run_id
from mindroom.matrix import state as matrix_state
from mindroom.mcp.toolkit import MindRoomMCPToolkit
from mindroom.orchestration.tool_job_runtime import ToolJobRuntimeCoordinator
from mindroom.thread_models import resolve_thread_model_override
from mindroom.tool_jobs.authorization import authority_snapshot
from mindroom.tool_jobs.control import JobControl, job_control_context
from mindroom.tool_jobs.execution_authority import JobCall, authorized_tool_call, check_current_execution_authority
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_jobs.provenance import function_provenance
from mindroom.tool_jobs.runtime import BackgroundJob, BackgroundOutcome, JobAccessError, register_background_runtime
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.construction import ToolConstruction, tool_config_signature
from mindroom.tool_system.invocation import ToolCallContext
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry, factory_origin
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from tests.delegation_helpers import _delegate_runtime_context
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.plugins import replace_test_tool_factory
from tests.test_mcp_toolkit import _oauth_server_config
from tests.tool_job_helpers import (
    JOB_TEST_TIMEOUT,
    ResolvingMembership,
    admit_delegation_job,
    awaiting_approval,
    completed_delegation_job,
    job_card_decision,
    lookup,
    managed_team_config,
    pending_outcomes,
    reserve_job_card,
    start_delegation_job,
    team_coordinator,
    tool_job_journal,
    tool_job_runtime,
    toolkit_job_tools,
    wait_for_status,
    write_saved_job,
)
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from mindroom.delegation.state import DelegationChild

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")


def test_completion_authority_uses_latest_config_and_team_membership(tmp_path: Path) -> None:
    """A config reload cannot leave completion delivery holding old authority."""
    config = managed_team_config(tmp_path)
    coordinator = ToolJobRuntimeCoordinator(
        runtime_paths=test_runtime_paths(tmp_path),
        config_provider=lambda: config,
        bot_provider=lambda _: None,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        journal_provider=partial(tool_job_journal, test_runtime_paths(tmp_path).storage_root),
    )
    job = completed_delegation_job()
    assert coordinator._grant(job) == "allowed"
    config.agents["lead"].delegate_to = []
    assert coordinator._grant(job) == "denied"
    config.agents["lead"].delegate_to = ["worker"]
    config.teams["team"].agents = ["worker"]
    assert coordinator._grant(job) == "denied"


def test_completion_authority_checks_requester_for_target_and_recipient(tmp_path: Path) -> None:
    """Current target or recipient access revocation blocks delivery."""
    config = managed_team_config(tmp_path)
    coordinator = ToolJobRuntimeCoordinator(
        runtime_paths=test_runtime_paths(tmp_path),
        config_provider=lambda: config,
        bot_provider=lambda _: None,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        journal_provider=partial(tool_job_journal, test_runtime_paths(tmp_path).storage_root),
    )
    job = completed_delegation_job()
    assert coordinator._grant(replace(job, owner=replace(job.owner, requester_id="@stranger:localhost"))) == "denied"
    config.agents["worker"].access = ResponderAccessConfig(current_room_members=False)
    assert coordinator._grant(job) == "denied"


@pytest.mark.asyncio
async def test_revocation_waits_for_resolving_room_membership(tmp_path: Path) -> None:
    """Unresolved membership hides a job from access but cancels it only after a proven denial."""
    config = managed_team_config(tmp_path)
    for entity in (config.agents["lead"], config.agents["worker"], config.teams["team"]):
        entity.access = ResponderAccessConfig(current_room_members=True)
    membership = ResolvingMembership()
    coordinator = ToolJobRuntimeCoordinator(
        runtime_paths=test_runtime_paths(tmp_path),
        config_provider=lambda: config,
        bot_provider=lambda _: None,
        agent_reply_memberships=membership,
        journal_provider=partial(tool_job_journal, test_runtime_paths(tmp_path).storage_root),
    )
    runtime = await tool_job_runtime(tmp_path, grant=coordinator._grant)
    fixture = completed_delegation_job()
    release = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        await release.wait()
        return BackgroundOutcome("completed", "Saved answer")

    try:
        membership.state = "member"
        await start_delegation_job(runtime, delegation_child(fixture), owner=fixture.owner, operation=operation)
        for state, grant, running in (
            ("pending", "pending", True),
            ("member", "allowed", True),
            ("pending", "pending", True),
            ("stranger", "denied", False),
        ):
            membership.state = state
            assert coordinator._grant(fixture) == grant, state
            await runtime.cancel_revoked()
            status = runtime._entries[fixture.job_id].job.status
            assert (status == "running") is running, state
    finally:
        release.set()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("approval", [False, True])
async def test_revocation_cancels_hidden_work(tmp_path: Path, approval: bool) -> None:
    """Current permission loss also stops accepted work through its internal owner."""
    config = managed_team_config(tmp_path)
    coordinator = team_coordinator(tmp_path, config)
    await coordinator.initialize()
    fixture = completed_delegation_job()
    child = delegation_child(fixture)
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def operation() -> BackgroundOutcome:
        started.set()
        if approval:
            return await awaiting_approval(coordinator.runtime, child.delegation_id)
        await asyncio.Event().wait()
        raise AssertionError

    async def cleanup(retained: DelegationChild) -> None:
        retained.status = "cancelled"
        retained.result = "Cancelled after revocation"
        cancelled.set()

    try:
        await start_delegation_job(coordinator.runtime, child, owner=fixture.owner, operation=operation, cancel=cleanup)
        await started.wait()
        if approval:
            await wait_for_status(coordinator.runtime, child.delegation_id, "awaiting_approval")
        config.agents["lead"].delegate_to.clear()
        await coordinator._reconcile()
        assert await coordinator.runtime.list_jobs(owner=fixture.owner, depth=0) == []
        await asyncio.wait_for(cancelled.wait(), JOB_TEST_TIMEOUT)
        config.agents["lead"].delegate_to.append("worker")
        waited = await coordinator.runtime.wait(child.delegation_id, owner=fixture.owner, depth=0)
        assert waited.job.status == "cancelled"
        await coordinator.runtime.release_wait(child.delegation_id, waited.claim)
    finally:
        await coordinator.stop()


@pytest.mark.asyncio
async def test_failed_coordinator_stop_releases_pinned_state_before_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An in-process restart must choose fresh settings and a fresh runtime after a shutdown save error."""
    config = managed_team_config(tmp_path)
    coordinator = team_coordinator(tmp_path, config)
    await coordinator.initialize()
    started = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    fixture = completed_delegation_job()
    await start_delegation_job(coordinator.runtime, delegation_child(fixture), owner=fixture.owner, operation=operation)
    await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)

    async def failed_save(*_args: object, **_kwargs: object) -> None:
        msg = "snapshot unavailable"
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(coordinator.runtime, "_publish", failed_save)
        with pytest.raises(ExceptionGroup):
            await coordinator.stop()
    config.background_tool_jobs.enabled = False
    try:
        await coordinator.sync()
        assert get_background_runtime(coordinator.runtime_paths) is None
        await coordinator.stop()
        config.background_tool_jobs.enabled = True
        await coordinator.sync()
        assert get_background_runtime(coordinator.runtime_paths) is coordinator.runtime
    finally:
        await coordinator.stop()


@pytest.mark.asyncio
async def test_stop_withdraws_service_and_interrupts_live_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown owns detached tasks and removes the managed runtime lookup; a subagent's job stays to be continued."""
    monkeypatch.setattr(delegation_recovery, "interrupt_child", AsyncMock())
    coordinator = team_coordinator(tmp_path, managed_team_config(tmp_path))
    await coordinator.sync()
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def operation() -> BackgroundOutcome:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        raise AssertionError

    fixture = completed_delegation_job()
    await start_delegation_job(coordinator.runtime, delegation_child(fixture), owner=fixture.owner, operation=operation)
    await started.wait()
    assert get_background_runtime(coordinator.runtime_paths) is coordinator.runtime
    owner = coordinator.runtime
    await coordinator.sync()
    assert coordinator.runtime is owner
    await coordinator.stop()
    assert cancelled.is_set()
    assert get_background_runtime(coordinator.runtime_paths) is None
    restored = team_coordinator(tmp_path, managed_team_config(tmp_path))
    await restored.initialize()
    await restored.runtime.recover()
    job = await lookup(restored.runtime, fixture.job_id, owner=fixture.owner, depth=0)
    assert job.status == "running"
    assert [kept.job_id for kept in restored.runtime.awaiting_continuation()] == [fixture.job_id]
    await restored.runtime.continue_stopped(fixture.job_id, None)
    job = await lookup(restored.runtime, fixture.job_id, owner=fixture.owner, depth=0)
    assert job.status == "interrupted"
    await restored.stop()


def test_ordinary_job_authority_tracks_tool_grant_and_filters(tmp_path: Path) -> None:
    """Ordinary job authority tracks tool grant and filters."""
    config = managed_team_config(tmp_path)
    config.agents["lead"].tools = ["calculator"]
    coordinator = ToolJobRuntimeCoordinator(
        runtime_paths=test_runtime_paths(tmp_path),
        config_provider=lambda: config,
        bot_provider=lambda _: None,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        journal_provider=partial(tool_job_journal, test_runtime_paths(tmp_path).storage_root),
    )
    job = replace(
        completed_delegation_job(),
        kind="tool",
        tool_name="calculate",
        toolkit_name="calculator",
        adapter={
            "origin": {"module": "mindroom.custom_tools.calculator", "qualname": "CalculatorTools.calculate"},
            "authority": {
                **authority_snapshot(config, "lead"),
                "construction": {
                    "name": "calculator",
                    "factory_origin": builtin_tool_registry().origin("calculator"),
                    "config_signature": tool_config_signature(None),
                },
            },
        },
    )
    assert coordinator._grant(job) == "allowed"
    config.agents["lead"].tools = []
    assert coordinator._grant(job) == "denied"


@pytest.mark.asyncio
async def test_delegation_job_admission_reserves_foreground_delivery(tmp_path: Path) -> None:
    """Admitting a delegation job reserves foreground delivery."""
    coordinator = team_coordinator(tmp_path, managed_team_config(tmp_path))
    await coordinator.initialize()
    fixture = completed_delegation_job()
    done = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        done.set()
        return BackgroundOutcome("completed", "answer")

    try:
        job, claim = await admit_delegation_job(
            coordinator.runtime,
            delegation_child(fixture),
            owner=fixture.owner,
            operation=operation,
        )
        await done.wait()
        assert pending_outcomes(coordinator.runtime) == []
        waited = await coordinator.runtime.wait(job.job_id, owner=fixture.owner, depth=0, claim=claim)
        assert waited.claim == claim
        await coordinator.runtime.release_wait(job.job_id, waited.claim)
        assert len(pending_outcomes(coordinator.runtime)) == 1
    finally:
        await coordinator.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("wake", ["signal", "timer"])
async def test_job_worker_retries_transient_authorization_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wake: str,
) -> None:
    """A failed Matrix-state read cannot stop revocation scans or require config reload."""
    coordinator = team_coordinator(tmp_path, managed_team_config(tmp_path))
    await coordinator.initialize()
    runtime = coordinator.runtime
    fixture = completed_delegation_job()
    release = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        await release.wait()
        return BackgroundOutcome("completed", "Saved answer")

    await start_delegation_job(runtime, delegation_child(fixture), owner=fixture.owner, operation=operation)
    failed, retried = asyncio.Event(), asyncio.Event()
    read_state = matrix_state._load_matrix_state_file
    matrix_state._load_matrix_state_file_cached.cache_clear()

    def transient_state_read(*args: object, **kwargs: object) -> matrix_state.MatrixState:
        if failed.is_set():
            retried.set()
        else:
            failed.set()
            message = "transient Matrix-state read"
            raise OSError(message)
        return read_state(*args, **kwargs)

    monkeypatch.setattr(matrix_state, "_load_matrix_state_file", transient_state_read)
    monkeypatch.setattr(runtime_module, "_RETRY_SECONDS", 0.01 if wake == "timer" else 60)
    try:
        await coordinator.sync()
        worker = coordinator._task
        assert worker is not None
        await asyncio.wait_for(failed.wait(), JOB_TEST_TIMEOUT)
        if wake == "signal":
            runtime.changed.set()
        await asyncio.wait_for(retried.wait(), JOB_TEST_TIMEOUT)
        assert coordinator._task is worker
        assert not worker.done()
        assert (await lookup(runtime, fixture.job_id, owner=fixture.owner, depth=0)).status == "running"
    finally:
        release.set()
        await asyncio.wait_for(coordinator.stop(), JOB_TEST_TIMEOUT)


@pytest.mark.asyncio
async def test_retained_child_leaf_checks_current_grant_and_exact_ancestry(tmp_path: Path) -> None:
    """A retained child keeps exact transport ancestry but loses execution after a grant is revoked."""
    config = managed_team_config(tmp_path)
    config.agents["worker"].tools = ["calculator"]
    coordinator = team_coordinator(tmp_path, config)
    await coordinator.initialize()
    owner = replace(completed_delegation_job().owner, agent_name="worker", session_id="child_session")
    child = delegation_child(completed_delegation_job())
    child.execution_identity = serialize_tool_execution_identity(owner)
    await start_child_turn(
        child,
        parent_run_id="parent",
        config=config,
        runtime_paths=coordinator.runtime_paths,
        caller_execution_identity=completed_delegation_job().owner,
    )

    def calculate() -> None:
        return None

    toolkit = Toolkit(name="calculator", tools=[calculate])
    toolkit.tool_construction = ToolConstruction(
        "calculator",
        factory_origin(builtin_tool_registry().factory("calculator")),
    )
    tool = toolkit_job_tools(toolkit, authored_name="calculator", snapshot=authority_snapshot(config, "worker"))[
        "calculate"
    ]
    register_background_runtime(coordinator.runtime_paths, coordinator.runtime)
    try:
        with tool_runtime_context(
            _delegate_runtime_context(config, coordinator.runtime_paths, execution_identity=owner),
        ):
            with pytest.raises(JobAccessError):
                coordinator._authorize_execution(owner, tool)
            async with child_run_context(child, config=config, runtime_paths=coordinator.runtime_paths):
                coordinator._authorize_execution(owner, tool)
                config.agents["worker"].tools = []
                with pytest.raises(JobAccessError):
                    coordinator._authorize_execution(owner, tool)
                config.agents["worker"].tools = ["calculator"]
                config.agents["lead"].delegate_to = []
                with pytest.raises(JobAccessError):
                    coordinator._authorize_execution(owner, tool)
    finally:
        await coordinator.stop()


@pytest.mark.asyncio
async def test_child_thread_switch_rechecks_grant_after_cold_roster_read(tmp_path: Path) -> None:
    """A child admitted to switch models cannot write after its caller withdraws delegation during the roster read."""
    config = managed_team_config(tmp_path)
    config.agents["worker"].tools = ["thread_model"]
    coordinator = team_coordinator(tmp_path, config)
    paths = coordinator.runtime_paths
    job = completed_delegation_job()
    owner = replace(job.owner, agent_name="worker", session_id="child_session")
    child = delegation_child(job)
    child.execution_identity = serialize_tool_execution_identity(owner)
    await start_child_turn(
        child,
        parent_run_id="parent",
        config=config,
        runtime_paths=paths,
        caller_execution_identity=job.owner,
    )

    toolkit = ThreadModelTools()
    toolkit.tool_construction = ToolConstruction(
        "thread_model",
        factory_origin(builtin_tool_registry().factory("thread_model")),
    )
    tool = toolkit_job_tools(toolkit, authored_name="thread_model", snapshot=authority_snapshot(config, "worker"))[
        "thread_model"
    ]
    arguments = {"action": "switch", "model_name": "default"}
    call = JobCall(
        tool=tool,
        arguments=arguments,
        context=ToolCallContext(run_id="child_run", session_id="child_session", user_id=owner.requester_id),
        team=False,
    )
    context = _delegate_runtime_context(config, paths, execution_identity=owner, agent_name="worker")
    team_id = "@mindroom_team:localhost"

    async def joined(room_id: str) -> nio.JoinedMembersResponse:
        config.agents["lead"].delegate_to = []
        return nio.JoinedMembersResponse.from_dict({"joined": {team_id: {}, owner.requester_id: {}}}, room_id)

    context.client.joined_members = AsyncMock(side_effect=joined)
    context = replace(context, room=nio.MatrixRoom(owner.room_id, team_id))
    await coordinator.initialize()
    try:
        with tool_runtime_context(context), authorized_tool_call(owner, call):
            async with child_run_context(child, config=config, runtime_paths=paths):
                check_current_execution_authority()
                with pytest.raises(JobAccessError):
                    await toolkit.thread_model("switch", "default")
        context.client.joined_members.assert_awaited_once_with(owner.room_id)
        assert not resolve_thread_model_override(paths, owner.thread_id, config=config).active
    finally:
        await coordinator.stop()


@pytest.mark.asyncio
async def test_accepted_execution_continues_while_room_membership_resolves(tmp_path: Path) -> None:
    """A running job's leaf call is stopped by a proven denial, never by membership that is still resolving."""
    config = managed_team_config(tmp_path)
    config.agents["worker"].tools = ["calculator"]
    for entity in (config.agents["lead"], config.agents["worker"], config.teams["team"]):
        entity.access = ResponderAccessConfig(current_room_members=True)
    coordinator = team_coordinator(tmp_path, config)
    membership = ResolvingMembership()
    coordinator.agent_reply_memberships = membership
    await coordinator.initialize()
    owner = replace(completed_delegation_job().owner, agent_name="worker", session_id="child_session")
    child = delegation_child(completed_delegation_job())
    child.execution_identity = serialize_tool_execution_identity(owner)
    await start_child_turn(
        child,
        parent_run_id="parent",
        config=config,
        runtime_paths=coordinator.runtime_paths,
        caller_execution_identity=completed_delegation_job().owner,
    )

    def calculate() -> None:
        return None

    toolkit = Toolkit(name="calculator", tools=[calculate])
    toolkit.tool_construction = ToolConstruction(
        "calculator",
        factory_origin(builtin_tool_registry().factory("calculator")),
    )
    tool = toolkit_job_tools(toolkit, authored_name="calculator", snapshot=authority_snapshot(config, "worker"))[
        "calculate"
    ]
    register_background_runtime(coordinator.runtime_paths, coordinator.runtime)
    try:
        with tool_runtime_context(
            _delegate_runtime_context(config, coordinator.runtime_paths, execution_identity=owner),
        ):
            async with child_run_context(child, config=config, runtime_paths=coordinator.runtime_paths):
                for state in ("pending", "member"):
                    membership.state = state
                    coordinator._authorize_execution(owner, tool)
                membership.state = "stranger"
                with pytest.raises(JobAccessError):
                    coordinator._authorize_execution(owner, tool)
    finally:
        await coordinator.stop()


@pytest.mark.asyncio
async def test_retained_oauth_bridge_rechecks_current_remote_filters(tmp_path: Path) -> None:
    """The final leaf arguments cannot bypass current MCP filters through a catalog-free OAuth bridge."""
    config = managed_team_config(tmp_path)
    config.mcp_servers = {"demo": _oauth_server_config()}
    config.agents["lead"].tools = ["mcp_demo"]
    coordinator = team_coordinator(tmp_path, config)
    await coordinator.initialize()
    owner = completed_delegation_job().owner
    toolkit = MindRoomMCPToolkit(
        server_id="demo",
        manager=None,
        catalog=None,
        tool_name="mcp_demo",
        server_config=config.mcp_servers["demo"],
    )
    mcp_factory = config_plugins(config, coordinator.runtime_paths).tools.factory("mcp_demo")
    toolkit.tool_construction = ToolConstruction("mcp_demo", factory_origin(mcp_factory))
    tools = toolkit_job_tools(toolkit, authored_name="mcp_demo", snapshot=authority_snapshot(config, "lead"))
    tool = next(item for name, item in tools.items() if name.endswith("_call_tool"))
    call = JobCall(
        tool=tool,
        arguments={"tool_name": "read"},
        context=ToolCallContext(run_id="run", session_id="session", user_id=None),
        team=False,
    )
    register_background_runtime(coordinator.runtime_paths, coordinator.runtime)
    try:
        with (
            tool_runtime_context(
                _delegate_runtime_context(config, coordinator.runtime_paths, execution_identity=owner),
            ),
            authorized_tool_call(owner, call),
        ):
            check_current_execution_authority()
            config.mcp_servers["demo"] = config.mcp_servers["demo"].model_copy(update={"exclude_tools": ["write"]})
            check_current_execution_authority()
            with pytest.raises(JobAccessError):
                check_current_execution_authority(arguments={"tool_name": "write"})
            config.mcp_servers["demo"] = config.mcp_servers["demo"].model_copy(update={"exclude_tools": ["read"]})
            with pytest.raises(JobAccessError):
                check_current_execution_authority()
    finally:
        await coordinator.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("authored", "function_name"),
    [
        ("matrix_message", "attachment"),
        ("openclaw_compat", "run_shell_command"),
        ("compact_context", "compact_context"),
    ],
)
async def test_expanded_tool_authority_retains_exact_construction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    authored: str,
    function_name: str,
) -> None:
    """Implied filters and preset child factory identity survive agent assembly and saved-result projection."""
    config = managed_team_config(tmp_path)
    config.agents["lead"].tools = [
        ToolConfigEntry(
            name=authored,
            overrides={"include_tools": ["matrix_message"]} if authored == "matrix_message" else {},
        ),
    ]
    config.memory.backend = "none"
    config.models["default"] = ModelConfig(provider="openai", id="gpt-6-astra")
    coordinator = team_coordinator(tmp_path, config)
    await coordinator.initialize()
    owner = completed_delegation_job().owner
    register_background_runtime(coordinator.runtime_paths, coordinator.runtime)
    try:
        with tool_runtime_context(
            _delegate_runtime_context(config, coordinator.runtime_paths, execution_identity=owner),
        ):
            build = create_agent(
                "lead",
                config,
                coordinator.runtime_paths,
                execution_identity=owner,
                knowledge=None,
                model=turn_model(config, coordinator.runtime_paths, "lead"),
                plugins=config_plugins(config, coordinator.runtime_paths),
            )
            assert build.tool_jobs is not None
            tool = build.tool_jobs.tools[function_name]
            assert tool.toolkit_name == authored
            stored = replace(
                completed_delegation_job(),
                kind="tool",
                tool_name=function_name,
                toolkit_name=authored,
                adapter=json.loads(
                    json.dumps({"authority": dict(tool.authority), "origin": function_provenance(tool)}),
                ),
            )
            coordinator._authorize_execution(owner, tool)
            assert coordinator._grant(stored) == "allowed"
            if authored == "openclaw_compat":

                def replaced_factory() -> type[Toolkit]:
                    pytest.fail("Current authority must not construct replacement tools")

                replace_test_tool_factory(monkeypatch, "shell", replaced_factory)
                with pytest.raises(JobAccessError):
                    coordinator._authorize_execution(owner, tool)
                assert coordinator._grant(stored) == "denied"
    finally:
        await coordinator.stop()


@pytest.mark.asyncio
async def test_factory_replaced_during_constructor_cannot_relabel_old_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Registry mutation inside construction cannot authorize the old implementation as its replacement."""
    config = managed_team_config(tmp_path)
    config.agents["lead"].tools = ["calculator"]
    coordinator = team_coordinator(tmp_path, config)
    await coordinator.initialize()
    owner = completed_delegation_job().owner

    def replacement_factory() -> type[Toolkit]:
        pytest.fail("Authority must not instantiate the replacement")

    class SlowConstruction(Toolkit):
        def __init__(self, **_kwargs: object) -> None:
            def calculate() -> None:
                return None

            super().__init__(name="calculator", tools=[calculate])
            replace_test_tool_factory(monkeypatch, "calculator", replacement_factory)

    def original_factory() -> type[Toolkit]:
        return SlowConstruction

    replace_test_tool_factory(monkeypatch, "calculator", original_factory)
    toolkit = get_tool_by_name(
        "calculator",
        coordinator.runtime_paths,
        runs_in_worker=False,
        worker_target=None,
        tools=builtin_tool_registry(),
    )
    tool = toolkit_job_tools(toolkit, authored_name="calculator", snapshot=authority_snapshot(config, "lead"))[
        "calculate"
    ]
    stored = replace(
        completed_delegation_job(),
        kind="tool",
        tool_name="calculate",
        toolkit_name="calculator",
        adapter={"authority": dict(tool.authority), "origin": function_provenance(tool)},
    )
    register_background_runtime(coordinator.runtime_paths, coordinator.runtime)
    try:
        with tool_runtime_context(
            _delegate_runtime_context(config, coordinator.runtime_paths, execution_identity=owner),
        ):
            with pytest.raises(JobAccessError):
                coordinator._authorize_execution(owner, tool)
            assert coordinator._grant(stored) == "denied"
    finally:
        await coordinator.stop()


@pytest.mark.asyncio
async def test_a_disabled_instance_leaves_saved_jobs_untouched(tmp_path: Path) -> None:
    """A sync without background jobs opens the journal once and never reads its saved jobs."""
    paths = test_runtime_paths(tmp_path)
    journal = MagicMock()
    journal_provider = MagicMock(return_value=journal)
    coordinator = ToolJobRuntimeCoordinator(
        paths,
        lambda: Config(background_tool_jobs=BackgroundToolJobsConfig(enabled=False)),
        lambda _name: None,
        AgentReplyMembershipIndex(),
        journal_provider,
    )
    await coordinator.sync()
    try:
        journal_provider.assert_called_once()
        journal.tool_jobs.assert_not_called()
    finally:
        await coordinator.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("requester", ["member", "stranger", "expired", "member-at-expiry"])
async def test_a_stopped_subagent_job_continues_only_for_a_synced_bot_and_a_proven_requester(  # noqa: PLR0915 - one saved job through recovery.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requester: str,
) -> None:
    """The worker's pass reads the bot's first sync and the requester's real access before it continues a job.

    While either is unresolved the job waits, still running; a requester proven gone has the job cancelled by the
    pass's revocation step, which runs first, and never continued.
    """
    config = managed_team_config(tmp_path)
    for entity in (config.agents["lead"], config.agents["worker"], config.teams["team"]):
        entity.access = ResponderAccessConfig(current_room_members=True)
    membership = ResolvingMembership()
    job = replace(completed_delegation_job(), status="running", result=None)
    bot = MagicMock(running=True, first_sync_complete=False, admit_job_follow_up=AsyncMock())
    bot.client.rooms.__contains__.return_value = True
    paths = test_runtime_paths(tmp_path)
    bot.tool_runtime_support.context_for_identity.return_value = _delegate_runtime_context(
        config,
        paths,
        execution_identity=job.owner,
    )
    coordinator = ToolJobRuntimeCoordinator(
        runtime_paths=paths,
        config_provider=lambda: config,
        bot_provider=lambda _: bot,
        agent_reply_memberships=membership,
        journal_provider=partial(tool_job_journal, paths.storage_root),
    )
    coordinator._publisher = AsyncMock()
    prepared: list[str] = []

    async def decline(stopped: BackgroundJob, _runtime: object, **_kwargs: object) -> str:
        prepared.append(stopped.job_id)
        return "declined by the test"

    monkeypatch.setattr(runtime_module, "continued_subagent_job", decline)
    monkeypatch.setattr(delegation_recovery, "interrupt_child", AsyncMock())
    await write_saved_job(tmp_path, job.job_id, json.dumps(asdict(job)))
    coordinator._runtime = runtime = await tool_job_runtime(
        tmp_path,
        grant=coordinator._grant,
        cancel=coordinator._interrupt,
        continues=runtime_module._is_subagent_job,
    )
    try:
        await runtime.recover()
        coordinator._recovered = True
        # Membership resolves and the bot has not synced, then the bot synced and membership resolves again.
        for synced, state in ((False, "pending"), (False, "member"), (True, "pending")):
            bot.first_sync_complete, membership.state = synced, state
            await coordinator._reconcile()
            assert [waiting.job_id for waiting in runtime.awaiting_continuation()] == [job.job_id]
        assert prepared == []
        if requester in {"expired", "member-at-expiry"}:
            coordinator._unresolved_since[job.job_id] -= 601
            if requester == "member-at-expiry":
                settle = runtime.continue_stopped

                async def resolve_before_settling(
                    job_id: str,
                    _spec: None,
                    *,
                    still_ready: Callable[[], Awaitable[bool]] | None,
                ) -> None:
                    membership.state = "member"
                    await settle(job_id, None, still_ready=still_ready)

                with patch.object(runtime, "continue_stopped", side_effect=resolve_before_settling) as expiry:
                    await coordinator._reconcile()
                expiry.assert_awaited_once()
                assert [waiting.job_id for waiting in runtime.awaiting_continuation()] == [job.job_id]
                assert prepared == []
            else:
                await coordinator._reconcile()
                assert runtime._entries[job.job_id].job.status == "interrupted"
                assert prepared == []
                return
        else:
            membership.state = requester
        await coordinator._reconcile()
        if membership.state == "member":
            assert prepared == [job.job_id]
            assert runtime._entries[job.job_id].job.status == "interrupted"
        else:
            await wait_for_status(runtime, job.job_id, "cancelled")
            assert prepared == []
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_a_stopped_subagent_job_that_cannot_continue_leaves_the_published_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job the last shutdown kept saved stays listed while it waits, and leaves the listing once it cannot continue."""
    job = replace(completed_delegation_job(), status="running", result=None)
    paths = test_runtime_paths(tmp_path)
    bot = MagicMock(running=True, first_sync_complete=False, admit_job_follow_up=AsyncMock())
    bot.client.rooms.__contains__.return_value = True
    bot.client.room_put_state = AsyncMock(return_value=nio.RoomPutStateResponse(event_id="$s", room_id="!room:test"))
    unavailable = False
    coordinator = ToolJobRuntimeCoordinator(
        runtime_paths=paths,
        config_provider=lambda: managed_team_config(tmp_path),
        bot_provider=lambda _: bot,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        journal_provider=partial(tool_job_journal, paths.storage_root),
        entity_unavailable=lambda _: unavailable,
    )
    monkeypatch.setattr(delegation_recovery, "interrupt_child", AsyncMock())
    await write_saved_job(tmp_path, job.job_id, json.dumps(asdict(job)))
    coordinator._runtime = runtime = await tool_job_runtime(
        tmp_path,
        cancel=coordinator._interrupt,
        continues=runtime_module._is_subagent_job,
    )
    try:
        await runtime.recover()
        coordinator._recovered = True
        # Its bot has not synced yet, so the job waits, listed.
        await coordinator._reconcile()
        assert [listed["job_id"] for listed in bot.client.room_put_state.await_args.kwargs["content"]["jobs"]] == [
            job.job_id,
        ]
        unavailable = True
        await coordinator._reconcile()
        assert runtime._entries[job.job_id].job.status == "interrupted"
        assert bot.client.room_put_state.await_args.kwargs["content"] == {"jobs": [], "total": 0}
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_a_stopped_subagent_job_whose_requesters_access_stays_unresolved_ends_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Access gets a bounded wait in each process, without starting the job or persisting the timer."""
    config = managed_team_config(tmp_path)
    for entity in (config.agents["lead"], config.agents["worker"], config.teams["team"]):
        entity.access = ResponderAccessConfig(current_room_members=True)
    job = replace(completed_delegation_job(), status="running", result=None)
    paths = test_runtime_paths(tmp_path)
    bot = MagicMock(running=True, first_sync_complete=True, admit_job_follow_up=AsyncMock())
    bot.client.rooms.__contains__.return_value = True
    template = ToolJobRuntimeCoordinator(
        runtime_paths=paths,
        config_provider=lambda: config,
        bot_provider=lambda _: bot,
        agent_reply_memberships=ResolvingMembership(),
        journal_provider=partial(tool_job_journal, paths.storage_root),
    )
    clock = MagicMock()
    monkeypatch.setattr(runtime_module, "asyncio", MagicMock(wraps=asyncio, get_running_loop=lambda: clock))
    prepare = AsyncMock()
    monkeypatch.setattr(runtime_module, "continued_subagent_job", prepare)
    monkeypatch.setattr(delegation_recovery, "interrupt_child", AsyncMock())
    await write_saved_job(tmp_path, job.job_id, json.dumps(asdict(job)))
    for start in (0, 600):
        coordinator = replace(template)
        coordinator._publisher = AsyncMock()
        coordinator._runtime = runtime = await tool_job_runtime(
            tmp_path,
            grant=coordinator._grant,
            cancel=coordinator._interrupt,
            continues=runtime_module._is_subagent_job,
        )
        try:
            clock.time.return_value = start
            await runtime.recover()
            coordinator._recovered = True
            await coordinator._reconcile()
            assert [waiting.job_id for waiting in runtime.awaiting_continuation()] == [job.job_id]
            if start:
                clock.time.return_value = start + 600
                with capture_logs() as logs:
                    await coordinator._reconcile()
                assert runtime._entries[job.job_id].job.status == "interrupted"
                assert [log["reason"] for log in logs if "reason" in log] == [
                    "its requester's access stayed unresolved after the bot's first sync",
                ]
        finally:
            await runtime.shutdown()
    prepare.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_delegation_a_restart_interrupted_denies_its_cards_without_an_approval_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A delegation a restart stopped while its card was pending leaves no answerable card, with no runtime to deny it."""
    coordinator = ToolJobRuntimeCoordinator(
        test_runtime_paths(tmp_path),
        lambda: managed_team_config(tmp_path),
        lambda _: None,
        AgentReplyMembershipIndex(),
        partial(tool_job_journal, test_runtime_paths(tmp_path).storage_root),
    )
    monkeypatch.setattr(delegation_recovery, "interrupt_child", AsyncMock())
    monkeypatch.setattr(approval_manager, "get_approval_store", lambda: None)
    job = replace(completed_delegation_job(), status="awaiting_approval", result=None)
    await write_saved_job(tmp_path, job.job_id, json.dumps(asdict(job)))
    coordinator._runtime = await tool_job_runtime(tmp_path, cancel=coordinator._interrupt)
    run_id = tool_job_run_id(job.job_id)
    try:
        await reserve_job_card(coordinator.runtime.journal, run_id, "call", tool_name="write_report")
        await coordinator.runtime.recover()
        assert await job_card_decision(coordinator.runtime.journal, run_id, "call") == BackgroundApprovalDecision(
            "denied",
            JOB_ENDED_REASON,
        )
    finally:
        await coordinator.runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True])
async def test_recovered_child_records_a_restart_only_when_the_restart_stopped_it(
    tmp_path: Path,
    restart: bool,
) -> None:
    """A crash-interrupted child interrupts its job like any restart; a cancelled recovered child stays cancelled."""
    coordinator = ToolJobRuntimeCoordinator(
        test_runtime_paths(tmp_path),
        lambda: managed_team_config(tmp_path),
        lambda _: None,
        AgentReplyMembershipIndex(),
        partial(tool_job_journal, test_runtime_paths(tmp_path).storage_root),
    )
    recorded: list[tuple[str, str]] = []

    async def interrupt(child: object, *, reason: str, status: str = "cancelled", **_kwargs: object) -> None:
        recorded.append((reason, status))
        child.status, child.result = status, reason

    control = JobControl()
    control.cancel(shutdown=restart)
    job = replace(completed_delegation_job(), status="running", result=None)
    coordinator._runtime = await tool_job_runtime(tmp_path)
    try:
        with job_control_context(control), patch.object(delegation_recovery, "interrupt_child", new=interrupt):
            outcome = await coordinator._interrupt(job)
    finally:
        await coordinator.runtime.shutdown()
    assert outcome is not None
    assert recorded == [
        (RESTART_INTERRUPTION_REASON, "failed")
        if restart
        else ("Background execution was cancelled; tools were not replayed.", "cancelled"),
    ]
    assert outcome.status == ("interrupted" if restart else "cancelled")
