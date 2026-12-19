"""A trusted Docker reply can name an isolated Kubernetes shell without moving its normal tools."""

from __future__ import annotations

import asyncio
import threading
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import nio
import pytest

from mindroom import agents
from mindroom.agent_cli.lifetime import response_cli_lifetime
from mindroom.agent_cli.minimal_agent import minimal_turn, prepare_minimal_catalog
from mindroom.agent_cli.protocol import ToolCallOperation
from mindroom.agent_cli.response_owner import bind_response_owner
from mindroom.agent_loop.spec import RunContext
from mindroom.approval.placement import approval_arguments, approval_tool_digest
from mindroom.authorization import is_sender_allowed_for_responder
from mindroom.bot_runtime_view import BotRuntimeState
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.worker_backend import WorkerBackendError, scratch_workers_enabled
from mindroom.constants import ORIGINAL_SENDER_KEY, SOURCE_KIND_KEY, resolve_runtime_paths
from mindroom.conversation_resolver import ConversationResolver, ConversationResolverDeps
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.ingress_validation import IngressValidator, IngressValidatorDeps
from mindroom.journal_dispatch import _route_as_message
from mindroom.llm.messages import system_text
from mindroom.logging_config import get_logger
from mindroom.response_turn import ResponseTurnContext
from mindroom.run_storage import RunStorage
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_jobs.execution import agent_tool_middleware
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_jobs.resources import execution_resources
from mindroom.tool_system import sandbox_proxy
from mindroom.tool_system.invocation import run_tool_call
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeSupport, tool_runtime_context
from mindroom.tool_system.toolkits import toolkit_function
from mindroom.tool_system.worker_routing import resolve_worker_target
from mindroom.workers import named
from mindroom.workers.models import WorkerSandboxConfig
from mindroom.workers.runtime import idle_worker_cleanup_owner, lease_primary_worker_manager
from tests.access_schema_support import (
    OBSERVER_USER_ID,
    joined_members_response,
    member_event,
    refresh_memberships,
    with_responder_access,
)
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids, persist_entity_accounts
from tests.minimal_agent_fixtures import agent_cli_api, settled_receipt  # noqa: F401 - pytest fixture
from tests.runtime_fakes import ready_runtime
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.test_ingress_validation import _route, _text
from tests.test_named_workers import _FakeBackend, _identity, _retired, _tool_context
from tests.test_sandbox_proxy import (
    _offered_entrypoint,
    _recording_client_class,
    _runner_routes_responder,
    _static_worker_manager_lease,
)
from tests.tool_job_helpers import job_actor, run_job_turn, tool_job_runtime, toolkit_job_tools
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.authoring import Toolkit
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


@pytest.fixture
def paths(tmp_path: Path) -> RuntimePaths:
    """A Docker runtime with the auxiliary scratch lane explicitly selected."""
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "primary",
        process_env={
            "MINDROOM_WORKER_BACKEND": "docker",
            "MINDROOM_SANDBOX_PROXY_TOKEN": "test-docker",
            "MINDROOM_SCRATCH_WORKER_BACKEND": "kubernetes",
            "MINDROOM_SCRATCH_WORKER_AUTH_TOKEN": "test-scratch",
            "MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "https://{worker}.scratch.example.org",
            "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30",
        },
    )


@pytest.fixture
def config() -> Config:
    """Use the same shared agent scope that Docker and Agent Keys already use."""
    return Config.model_validate(
        {
            "defaults": {"allow_shell_without_worker": True},
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "code": {
                    "display_name": "Code",
                    "tools": ["shell"],
                    "worker_scope": "shared",
                    "worker_tools": [],
                    "named_workers": 2,
                },
            },
        },
    )


def _shell(paths: RuntimePaths, config: Config) -> Toolkit:
    return get_tool_by_name(
        "shell",
        paths,
        tools=builtin_tool_registry(),
        runs_in_worker=False,
        runtime_config=config,
        tool_config_overrides={"shell_path_prepend": "/local-only/bin"},
        worker_target=resolve_worker_target("shared", "code", _identity()),
    )


@pytest.fixture
def reply(paths: RuntimePaths, config: Config) -> ToolRuntimeContext:
    """A reply capability as well as its requester, allowing tests to revoke either independently."""
    return replace(
        _tool_context(paths, config=config),
        config_provider=lambda: config,
        _matrix_reply_available=True,
        _interactive_reply_requester_id=_identity().requester_id,
    )


@pytest.mark.asyncio
async def test_named_shell_reuses_only_its_replies_empty_scratch(
    paths: RuntimePaths,
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Real shell execution stays local unless explicitly named; the test runner sees only empty scratch."""
    live = config
    context = replace(
        _tool_context(paths, config=config),
        config_provider=lambda: live,
        _matrix_reply_available=True,
        _interactive_reply_requester_id=_identity().requester_id,
    )
    backend = _FakeBackend()
    posts = []
    runner = replace(paths, storage_root=tmp_path / "remote", process_env={})

    def lease(_paths: RuntimePaths, *, auxiliary_scratch: bool, **_kwargs: object) -> object:
        assert auxiliary_scratch
        return _static_worker_manager_lease(backend)

    monkeypatch.setattr(sandbox_proxy, "lease_primary_worker_manager", lease)
    monkeypatch.setattr(named, "lease_configured_primary_worker_manager", lease)
    monkeypatch.setattr(
        httpx,
        "Client",
        _recording_client_class(captured_calls=posts, responder=_runner_routes_responder(runner)),
    )
    with idle_worker_cleanup_owner(), tool_runtime_context(context):
        shell = _shell(paths, config)
        run = _offered_entrypoint(shell, "run_shell_command")
        async with execution_resources(response=True):
            assert await run(args="printf local") == "local"
            assert await run(args="printf local", worker=None) == "local"
            assert await run(args="echo isolated > mark", worker="backend", resource_profile="large") == (
                "[worker: backend, started]\n"
            )
            assert await run(args="cat mark", worker="backend") == "[worker: backend]\nisolated"
            live = config.model_copy(deep=True)
            live.agents["code"].worker_tools = ["shell"]
            with pytest.raises(named.NamedWorkerError, match="require explicit local placement"):
                await run(args="cat mark", worker="backend")
    assert len(posts) == 2
    assert all(body["sandbox"] and not body["execution_env"] and body["base_dir"] is None for _, body in posts)
    assert "/local-only/bin" not in repr(posts)
    first, reused = backend.specs
    assert first == reused
    assert first.resource_profile == "large"
    assert first.sandbox == WorkerSandboxConfig()
    assert not first.private_agent_names
    assert first.state_scope_worker_key == "v1:default:user_agent:~@alice:example.org:code"
    assert await _retired(backend) == [first.worker_key]
    assert config.resolve_agent("code").policy.effective_execution_scope == "shared"


@pytest.mark.parametrize(
    "override",
    [
        {"MINDROOM_SCRATCH_WORKER_BACKEND": "docker"},
        {"MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": ""},
        {"MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "http://{worker}.scratch.example.org"},
        {"MINDROOM_SCRATCH_WORKER_AUTH_TOKEN": ""},
        {"MINDROOM_SCRATCH_WORKER_AUTH_TOKEN": "test-docker"},
        {"MINDROOM_SANDBOX_PROXY_TOKEN": ""},
        {"MINDROOM_KUBERNETES_WORKER_ENABLE_SERVICE_LINKS": "true"},
    ],
)
def test_unsafe_auxiliary_config_cannot_lease_any_backend(paths: RuntimePaths, override: dict[str, str]) -> None:
    """Partial or unsafe opt-in cannot build even an ordinary Kubernetes or Docker backend for a named call."""
    settings = {**paths.process_env, "MINDROOM_KUBERNETES_WORKER_IMAGE": "runner:test", **override}
    paths = replace(paths, process_env=settings)
    assert not scratch_workers_enabled(paths)
    with pytest.raises(WorkerBackendError):
        lease_primary_worker_manager(paths, proxy_url=None, proxy_token=None, auxiliary_scratch=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "workflow_owner"),
    [
        ({"_matrix_reply_available": False}, False),
        ({"_interactive_reply_requester_id": None}, False),
        ({"_delegated_child": True}, False),
        ({"_matrix_reply_available": False, "_delegated_child": False}, False),  # workflow self-copy
        ({"automation_origin": "scheduled"}, False),
        ({"requester_id": "@someone-else:example.org"}, False),
        ({}, True),
        (None, False),  # detached; the retained toolkit still has its original requester and agent
    ],
)
async def test_retained_shell_refuses_named_dispatch_without_the_reply_capability(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object] | None,
    workflow_owner: bool,
) -> None:
    """A retained function cannot start scratch from a synthetic, delegated, automated, or detached call."""
    lease = Mock(side_effect=AssertionError("no worker manager should be leased"))
    monkeypatch.setattr(sandbox_proxy, "lease_primary_worker_manager", lease)
    context = None if overrides is None else replace(reply, **overrides)
    with idle_worker_cleanup_owner(), tool_runtime_context(reply):
        run = _offered_entrypoint(_shell(paths, config), "run_shell_command")
        async with execution_resources(response=True):
            with (
                tool_runtime_context(context),
                named.named_worker_owner("workflow-synthetic-shell") if workflow_owner else nullcontext(),
            ):
                with pytest.raises(named.NamedWorkerError, match="live top-level interactive reply"):
                    await run(args="printf wrong", worker="backend")
                offered = toolkit_function(_shell(paths, config), "run_shell_command")
                assert offered is not None
                assert "worker" not in offered.parameters["properties"]
    lease.assert_not_called()


@pytest.mark.asyncio
async def test_auxiliary_shell_invalid_options_and_unavailable_backend_never_run_locally(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Named intent survives bad selectors and cluster failures instead of reaching the local shell."""
    lease = Mock(side_effect=WorkerBackendError("cluster unavailable"))
    monkeypatch.setattr(sandbox_proxy, "lease_primary_worker_manager", lease)
    with idle_worker_cleanup_owner(), tool_runtime_context(reply):
        async with execution_resources(response=True):
            run = _offered_entrypoint(_shell(paths, config), "run_shell_command")
            mark = tmp_path / "never-written"
            command = f"touch {mark}"
            for kwargs in (
                {"worker": "bad/path"},
                {"worker": False},
                {"worker": "backend", "sandbox": False},
                {"worker": "backend", "mount_dir": "repo"},
                {"worker": "backend", "mount_read_only": True},
                {"worker": "backend", "resource_profile": "unbounded"},
                {"worker": None, "resource_profile": "large"},
            ):
                with pytest.raises(named.NamedWorkerError):
                    await run(args=command, **kwargs)
            lease.assert_not_called()
            with pytest.raises(WorkerBackendError, match="cluster unavailable"):
                await run(args=command, worker="backend")
            assert not mark.exists()
            assert await run(args="printf still-local", worker=None) == "still-local"


def test_auxiliary_shell_approval_is_distinct_from_exclusive_and_ordinary_placement(paths: RuntimePaths) -> None:
    """Approvals bind this lane only for fresh named shell placement, never for delegates or the usual shell."""
    primary = replace(paths, process_env={**paths.process_env, "MINDROOM_SCRATCH_WORKER_BACKEND": ""})
    exclusive = replace(paths, process_env={**paths.process_env, "MINDROOM_WORKER_BACKEND": "kubernetes"})
    named_call = {"worker": "backend", "resource_profile": "large"}
    assert len({approval_tool_digest("run_shell_command", named_call, p) for p in (paths, primary, exclusive)}) == 3
    assert approval_arguments("run_shell_command", named_call, paths) == {**named_call, "sandbox": True}
    for function, arguments in (
        ("run_shell_command", {"worker": None}),
        ("run_subagent", {"agent": "code", "dedicated_worker": True}),
    ):
        assert approval_tool_digest(function, arguments, paths) == approval_tool_digest(function, arguments, primary)
        assert approval_arguments(function, arguments, paths) == arguments


@pytest.mark.parametrize("deferred", [False, True])
def test_minimal_reply_discovers_auxiliary_shell_without_switching_workspace(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    deferred: bool,
) -> None:
    """Minimal Bash advertises worker placement through the CLI even when its shell is deferred."""
    if deferred:
        config.agents["code"].tools = [{"shell": {"defer": True}}]
    persist_entity_accounts(config, paths)
    with idle_worker_cleanup_owner(), tool_runtime_context(reply):
        build = agents.create_agent(
            "code",
            config,
            paths,
            reply.execution_identity,
            agent_mode="minimal",
            knowledge=None,
            model=turn_model(config, paths, "code"),
            plugins=config_plugins(config, paths),
        )
    turn = minimal_turn(
        build,
        session_preamble="",
        transient_memory="",
        system_enrichment=(),
        transient_enrichment=(),
    )
    prompt = system_text(turn.system_messages)
    assert "mindroom-agent workers run NAME -- COMMAND" in prompt
    assert "ordinary Bash commands stay local" in prompt


@pytest.mark.asyncio
async def test_auxiliary_shell_refuses_service_before_job_admission(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A service request is rejected before it can lose the reserved service argument on its way to the proxy."""
    lease = Mock(side_effect=AssertionError("no worker manager should be leased"))
    monkeypatch.setattr(sandbox_proxy, "lease_primary_worker_manager", lease)
    runtime = await tool_job_runtime(paths.storage_root)
    try:
        with idle_worker_cleanup_owner(), tool_runtime_context(reply), background_runtime_scope(paths, runtime):
            shell = _shell(paths, config)
            actor = job_actor(*toolkit_job_tools(shell, authored_name="shell").values(), name="code")
            model = ScriptedModel(
                [
                    calls(tool_call("run_shell_command", "named", args="true", worker="backend", service=True)),
                    answer("done"),
                ],
            )
            async with execution_resources(response=True):
                record = await run_job_turn(actor, model)
        [refused] = record.tools
        assert refused.is_error
        assert "only supported for local shell calls" in str(refused.result)
        assert not await runtime.list_jobs(owner=reply.execution_identity, depth=0)
        lease.assert_not_called()
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_auxiliary_admission_rechecks_live_placement_after_worker_start(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A grant withdrawn while the cluster is provisioning cannot send the command to the ready runner."""
    backend = _FakeBackend()
    client = Mock(side_effect=AssertionError("revoked call reached the runner"))
    live = config

    def revoke() -> None:
        nonlocal live
        live = config.model_copy(deep=True)
        live.agents["code"].named_workers = 0

    def lease(*_args: object, **_kwargs: object) -> object:
        return _static_worker_manager_lease(backend)

    monkeypatch.setattr(sandbox_proxy, "lease_primary_worker_manager", lease)
    monkeypatch.setattr(named, "lease_configured_primary_worker_manager", lease)
    monkeypatch.setattr(httpx, "Client", client)
    backend.after_listing = revoke
    with idle_worker_cleanup_owner(), tool_runtime_context(replace(reply, config_provider=lambda: live)):
        run = _offered_entrypoint(_shell(paths, config), "run_shell_command")
        async with execution_resources(response=True):
            with pytest.raises(named.NamedWorkerError, match="Named workers are off"):
                await run(args="printf never", worker="backend")
    [started] = backend.specs
    assert await _retired(backend) == [started.worker_key]
    client.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("source", ["bot", "person", "steward", "scheduled-relay", "visible-router-relay"])
async def test_auxiliary_reply_requires_human_authorship_at_matrix_ingress(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    source: str,
) -> None:
    """Authorized bots and relays still wake the agent, but only a person or their verified handoff gets scratch."""
    bot, person = "@bot:example.org", "@user:localhost"
    config.bot_accounts = [bot]
    config.agents["sender"] = AgentConfig(display_name="Sender")
    with_responder_access(config, "code", users=[bot, person])
    ids = entity_ids(config, paths)
    matrix_id = ids["code"]
    runtime = BotRuntimeState(orchestrator=ready_runtime(config, paths), client=AsyncMock(rooms={}))
    policy = Mock()
    policy.can_reply_to_sender_in_room.side_effect = lambda sender, room_id, **_kwargs: is_sender_allowed_for_responder(
        sender,
        "code",
        room_id,
        config,
        paths,
        runtime.agent_reply_memberships,
    )
    validator = IngressValidator(
        IngressValidatorDeps(
            runtime,
            paths,
            "code",
            matrix_id,
            Mock(is_handled=AsyncMock(return_value=False)),
            policy,
            AsyncMock(),
        ),
    )
    resolver = ConversationResolver(
        ConversationResolverDeps(
            runtime,
            get_logger(__name__),
            paths,
            "code",
            matrix_id,
            reply.conversation_reader,
            reply.relations,
            AsyncMock(),
        ),
    )
    support = ToolRuntimeSupport(
        runtime,
        paths,
        paths.storage_root,
        "code",
        matrix_id,
        resolver,
        Mock(bindings=lambda: reply.hooks),
        Mock(),
    )
    mentions = {"m.mentions": {"user_ids": [matrix_id.full_id]}}
    if source == "steward":
        event = _route_as_message(_route(ids["router"].full_id, matrix_id.full_id))
    elif source in {"scheduled-relay", "visible-router-relay"}:
        # matrix_message stamps this exact requester attribution, even in a scheduled turn, with no automation marker.
        event = _text(
            ids["sender" if source == "scheduled-relay" else "router"].full_id,
            "Do work",
            **(mentions | {ORIGINAL_SENDER_KEY: person, SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND}),
        )
    else:
        event = _text(bot if source == "bot" else person, "Do work", **mentions)
    room = nio.MatrixRoom(reply.room_id, matrix_id.full_id)
    facts = validator.classify(event, room_id=room.room_id)
    assert await validator.precheck_event(room, event, facts)
    assert facts.origin.may_answer_interactive_prompt
    envelope = resolver.build_envelope(event=event, facts=facts, target=reply.target)
    context = support.build_turn_context(
        reply.target,
        user_id=facts.run_requester_id,
        source_envelope=envelope,
        turn_id=event.event_id,
    )
    with idle_worker_cleanup_owner(), tool_runtime_context(replace(context, _matrix_reply_available=True)):
        offered = toolkit_function(_shell(paths, config), "run_shell_command")
        assert offered is not None
        allowed = source in {"person", "steward"}
        assert ("worker" in offered.parameters["properties"]) is allowed
        if not allowed:
            with tool_runtime_context(reply):
                retained = _offered_entrypoint(_shell(paths, config), "run_shell_command")
            with pytest.raises(named.NamedWorkerError, match="live top-level interactive reply"):
                await retained(args="true", worker="backend")


async def _room_granted_reply(paths: RuntimePaths, config: Config, reply: ToolRuntimeContext) -> ToolRuntimeContext:
    with_responder_access(config, "code", current_room_members=True)
    persist_entity_accounts(config, paths)
    orchestrator = ready_runtime(config, paths)
    index = orchestrator.agent_reply_memberships
    client = AsyncMock()
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[reply.room_id])
    client.joined_members.return_value = joined_members_response(reply.room_id, reply.requester_id)
    await refresh_memberships(index, config, paths, client)
    return replace(reply, orchestrator=orchestrator, agent_reply_memberships=index)


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api", "enforce_turn_authorization")
@pytest.mark.parametrize("revoked", [False, True], ids=["authorized", "revoked"])
async def test_deferred_cli_named_shell_rechecks_room_grant_after_warmup(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    revoked: bool,
) -> None:
    """The CLI's exact deferred binding must still be authorized when the ready runner receives its command."""
    config.agents["code"].tools = [{"shell": {"defer": True}}]
    reply = await _room_granted_reply(paths, config, reply)
    index = reply.require_agent_reply_memberships()
    backend = _FakeBackend()
    release = backend.hold_starts = threading.Event()
    posts = []

    def lease(*_args: object, **_kwargs: object) -> object:
        return _static_worker_manager_lease(backend)

    monkeypatch.setattr(sandbox_proxy, "lease_primary_worker_manager", lease)
    monkeypatch.setattr(named, "lease_configured_primary_worker_manager", lease)
    monkeypatch.setattr(
        httpx,
        "Client",
        _recording_client_class(
            captured_calls=posts,
            responder=lambda *_: {"ok": True, "result": "ran"},
        ),
    )
    session = ConversationSession(session_id=reply.session_id, kind="agent", owner_id="code")
    run = RunContext(run_id="generation-1", user_id=reply.requester_id, session=session)
    response = ResponseTurnContext(
        entity_label="code",
        session_id=reply.session_id,
        run_id=run.run_id,
        correlation_id="correlation",
        reply_to_event_id=reply.reply_to_event_id,
        room_id=reply.room_id,
        thread_id=reply.resolved_thread_id,
        requester_id=reply.requester_id,
        matrix_run_metadata=None,
    )
    runtime = await tool_job_runtime(paths.storage_root)
    try:
        with idle_worker_cleanup_owner(), tool_runtime_context(reply), background_runtime_scope(paths, runtime):
            build = agents.create_agent(
                "code",
                config,
                paths,
                reply.execution_identity,
                agent_mode="minimal",
                knowledge=None,
                model=turn_model(config, paths, "code"),
                plugins=config_plugins(config, paths),
            )
            assert build.tool_jobs is not None
            assert "run_shell_command" not in build.tool_jobs.tools
            async with execution_resources(response=True), response_cli_lifetime() as lifetime:
                catalog = await prepare_minimal_catalog(
                    build,
                    run=run,
                    storage=RunStorage(None, session, None),
                    delegation_depth=0,
                )
                owner = bind_response_owner(
                    catalog,
                    lifetime=lifetime,
                    response_context=response,
                    context_documents={},
                    output_file_policy=None,
                    delegation_depth=0,
                    refresh_scheduler=None,
                    reload_ends_run=True,
                )
                async with owner._window("bash") as window:
                    queued = await owner.operation(
                        window=window,
                        operation=ToolCallOperation(
                            operation="tools.call",
                            call_id=uuid4(),
                            toolkit="shell",
                            function="run_shell_command",
                            arguments={"args": "printf ran", "worker": "backend", "resource_profile": "large"},
                        ),
                    )
                    try:
                        assert await asyncio.to_thread(backend.entered.acquire, timeout=SETTLE_TIMEOUT_SECONDS)
                        if revoked:
                            assert index.apply_member_event(
                                config,
                                reply.room_id,
                                member_event(reply.requester_id, "leave", previous="join"),
                                control_user_id=OBSERVER_USER_ID,
                            )
                    finally:
                        release.set()
                    receipt = await settled_receipt(owner, queued["call_id"])
        if revoked:
            assert receipt["status"] == "failed"
            assert "Current authorization no longer permits" in str(receipt["outcome"])
            assert not posts
        else:
            assert receipt["status"] == "completed"
            assert len(posts) == 1
        [worker] = backend.specs
        assert await _retired(backend) == [worker.worker_key]
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_native_auxiliary_shell_keeps_its_exact_grant_without_background_jobs(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disabling background jobs does not disable live authorization of named scratch shells."""
    config.background_tool_jobs.enabled = False
    reply = await _room_granted_reply(paths, config, reply)
    coordinator = reply.orchestrator._tool_job_runtime
    index = reply.require_agent_reply_memberships()
    backend = _FakeBackend()
    backend.after_listing = lambda: index.apply_member_event(
        config,
        reply.room_id,
        member_event(reply.requester_id, "leave", previous="join"),
        control_user_id=OBSERVER_USER_ID,
    )
    client = Mock(side_effect=AssertionError("revoked call reached the runner"))

    def lease(*_args: object, **_kwargs: object) -> object:
        return _static_worker_manager_lease(backend)

    monkeypatch.setattr(sandbox_proxy, "lease_primary_worker_manager", lease)
    monkeypatch.setattr(named, "lease_configured_primary_worker_manager", lease)
    monkeypatch.setattr(httpx, "Client", client)
    coordinator.publish_authorizer()
    try:
        with idle_worker_cleanup_owner(), tool_runtime_context(reply):
            build = agents.create_agent(
                "code",
                config,
                paths,
                reply.execution_identity,
                knowledge=None,
                model=turn_model(config, paths, "code"),
                plugins=config_plugins(config, paths),
            )
            run = RunContext(
                run_id="run",
                user_id=reply.requester_id,
                session=ConversationSession(
                    session_id=reply.session_id,
                    kind="agent",
                    owner_id="code",
                ),
            )
            async with execution_resources(response=True):
                result = await run_tool_call(
                    build.spec.functions["run_shell_command"],
                    {"args": "printf never", "worker": "backend"},
                    run.call_context("named"),
                    middleware=agent_tool_middleware(build),
                )
        assert "Tool execution is no longer authorized" in result.failure_text
        [worker] = backend.specs
        assert await _retired(backend) == [worker.worker_key]
        client.assert_not_called()
    finally:
        coordinator.release_instance()
