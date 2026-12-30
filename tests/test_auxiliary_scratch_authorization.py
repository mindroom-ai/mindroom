"""Auxiliary scratch follows the live, authorized shell grant."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import nio
import pytest

from mindroom.agent_cli.minimal_agent import prepare_minimal_catalog
from mindroom.agent_cli.protocol import ToolCallOperation
from mindroom.agent_loop.spec import RunContext
from mindroom.ai import ai_response
from mindroom.approval.placement import _approval_tool_digest
from mindroom.approval.response import identify_approval_tools, plan_approval_calls
from mindroom.approval.tool_owners import authorize_prepared_tool_call
from mindroom.authorization import is_sender_allowed_for_responder
from mindroom.bot_runtime_view import BotRuntimeState
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.constants import ORIGINAL_SENDER_KEY, SOURCE_KIND_KEY
from mindroom.conversation_resolver import ConversationResolver, ConversationResolverDeps
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.event_journal.store import EventJournalStore
from mindroom.hooks.context import MessageEnvelope
from mindroom.ingress_validation import IngressValidator, IngressValidatorDeps
from mindroom.journal_dispatch import _route_as_message
from mindroom.llm.messages import system_text
from mindroom.llm.runs import RunRequirement
from mindroom.logging_config import get_logger
from mindroom.response_turn import (
    CompletedApprovalRun,
    PausedAnswer,
    PausedAttempt,
    ResponsePausedForApproval,
)
from mindroom.run_storage import RunStorage
from mindroom.session_storage.types import ConversationSession
from mindroom.shell.runner import ShellRunResult, run_foreground
from mindroom.tool_jobs.execution import agent_tool_middleware
from mindroom.tool_jobs.resources import execution_resources
from mindroom.tool_system.agent_tool_calls import AgentToolCallStep, execute_agent_tool_call
from mindroom.tool_system.cli_events import emit_cli_suspension
from mindroom.tool_system.invocation import run_tool_call
from mindroom.tool_system.runtime_context import ToolRuntimeSupport, tool_runtime_context
from mindroom.tool_system.tool_access import ToolKey
from mindroom.tool_system.toolkits import toolkit_function
from mindroom.tools import shell as shell_module
from mindroom.workers.models import WorkerSandboxConfig
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.access_schema_support import (
    OBSERVER_USER_ID,
    member_event,
    with_responder_access,
)
from tests.approval_continuation_helpers import approval_continuation, decided_calls
from tests.auxiliary_shell_helpers import (  # noqa: F401 - pytest fixtures
    _room_granted_reply,
    _shell,
    aux_config,
    aux_paths,
    aux_reply,
    build_agent,
    route_scratch,
)
from tests.delegation_helpers import approval_executor
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.minimal_agent_fixtures import (  # noqa: F401 - pytest fixture
    agent_cli_api,
    cli_window,
    settled_receipt,
    shell_cli_owner,
)
from tests.reply_span_helpers import paused_for_approval
from tests.runtime_fakes import ready_runtime
from tests.support.turn_inputs import make_ingress_facts
from tests.support.turn_mocks import install_model_providers, make_turn_context
from tests.test_agent_cli_shell_access import running_api  # noqa: F401 - pytest fixture
from tests.test_event_journal_store import admit
from tests.test_ingress_validation import _route, _text
from tests.test_named_workers import _FakeBackend, _retired, file_transfer_runner  # noqa: F401 - pytest fixture
from tests.test_sandbox_proxy import (
    _recording_client_class,
    _runner_routes_responder,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    from mindroom.agent_cli.session import TurnToolRegistry
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.workers.models import WorkerHandle, WorkerSpec


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("source", ["bot", "person", "steward", "scheduled-relay", "visible-router-relay", "alias"])
async def test_auxiliary_scratch_follows_admitted_matrix_turns(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    """Once a turn is admitted, its live shell grant does not depend on its transport author."""
    bot, person = "@bot:example.org", "@user:localhost"
    sender = person
    if source == "alias":
        sender = "@bridge-user:localhost"
        config.authorization.aliases = {person: [sender]}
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
    support = _reply_support(runtime, reply)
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
        event = _text(bot if source == "bot" else sender, "Do work", **mentions)
    room = nio.MatrixRoom(reply.room_id, matrix_id.full_id)
    facts = validator.classify(event, room_id=room.room_id)
    assert await validator.precheck_event(room, event, facts)
    assert facts.origin.may_answer_interactive_prompt
    envelope = support.resolver.build_envelope(event=event, facts=facts, target=reply.target)
    context = support.build_turn_context(
        reply.target,
        user_id=facts.run_requester_id,
        source_envelope=envelope,
        turn_id=event.event_id,
    )
    with (
        idle_worker_cleanup_owner(auxiliary_scratch=True),
        tool_runtime_context(replace(context, _matrix_reply_available=True)),
    ):
        assert toolkit_function(_shell(paths, config), "run_worker_command") is not None
        if source == "alias":
            assert facts.run_requester_id == person
        backend = _FakeBackend()
        posts = []
        route_scratch(monkeypatch, backend)
        monkeypatch.setattr(httpx, "Client", _recording_client_class(captured_calls=posts))
        coordinator = runtime.orchestrator._tool_job_runtime
        coordinator.publish_authorizer()
        try:
            build = build_agent(paths, config, context)
            async with execution_resources(response=True):
                result = await run_tool_call(
                    build.spec.functions["run_worker_command"],
                    {"args": "printf remote", "worker": "backend"},
                    _run_context(context).call_context("scratch"),
                    middleware=agent_tool_middleware(build),
                )
            assert result.succeeded, result.failure_text
            assert len(posts) == 1
            assert await _retired(backend) == [spec.worker_key for spec in backend.specs]
        finally:
            coordinator.release_instance()


def _reply_support(runtime: BotRuntimeState, reply: ToolRuntimeContext) -> ToolRuntimeSupport:
    paths = reply.runtime_paths
    matrix_id = entity_ids(runtime.config, paths)["code"]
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
    return ToolRuntimeSupport(
        runtime,
        paths,
        paths.storage_root,
        "code",
        matrix_id,
        resolver,
        Mock(bindings=lambda: reply.hooks),
        Mock(),
    )


def _run_context(reply: ToolRuntimeContext) -> RunContext:
    return RunContext(
        run_id="run",
        user_id=reply.requester_id,
        session=ConversationSession(session_id=reply.session_id, kind="agent", owner_id="code"),
    )


def _withdraw_membership(reply: ToolRuntimeContext) -> None:
    assert reply.require_agent_reply_memberships().apply_member_event(
        reply.config,
        reply.room_id,
        member_event(reply.requester_id, "leave", previous="join"),
        control_user_id=OBSERVER_USER_ID,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("state", ["authorized", "revoked", "no-cleanup"])
async def test_deferred_cli_named_shell_rechecks_room_grant_after_warmup(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
) -> None:
    """The prepared CLI binding must still be authorized when the ready runner receives its command."""
    config.agents["code"].tools = [{"shell": {"defer": True}}]
    reply = await _room_granted_reply(paths, config, reply)
    backend = _FakeBackend()
    if state == "revoked":
        backend.after_listing = lambda: _withdraw_membership(reply)
    route_scratch(monkeypatch, backend)
    posts = []
    monkeypatch.setattr(
        httpx,
        "Client",
        _recording_client_class(
            captured_calls=posts,
            responder=lambda *_: {"ok": True, "result": "ran"},
        ),
    )
    run = _run_context(reply)
    with idle_worker_cleanup_owner(auxiliary_scratch=state != "no-cleanup"), tool_runtime_context(reply):
        build = build_agent(paths, config, reply, minimal=True)
        assert build.tool_jobs is not None
        assert "run_worker_command" not in build.tool_jobs.tools
        async with execution_resources(response=True):
            catalog = await prepare_minimal_catalog(
                build,
                run=run,
                storage=RunStorage(None, run.session, None),
                delegation_depth=0,
            )
            try:
                if state == "no-cleanup":
                    with pytest.raises(ValueError, match="has no function 'run_worker_command'"):
                        await catalog.bind(ToolKey("shell", "run_worker_command"))
                    assert not posts
                    assert not backend.specs
                    return
                binding = await catalog.bind(ToolKey("shell", "run_worker_command"))
                target = reply.resolve_worker_target()
                events = [
                    event
                    async for event in execute_agent_tool_call(
                        binding,
                        "cli-call",
                        {"args": "printf ran", "worker": "backend", "resource_profile": "large"},
                        authorize=lambda: authorize_prepared_tool_call(binding, expected_worker_target=target),
                    )
                ]
            finally:
                await catalog.close()
    outcome = events[-1]
    assert isinstance(outcome, AgentToolCallStep)
    if state == "revoked":
        assert outcome.call.is_error
        assert "Current authorization no longer permits" in str(outcome.call.result)
        assert not posts
    else:
        assert not outcome.call.is_error
        assert len(posts) == 1
    assert await _retired(backend) == [backend.specs[0].worker_key]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("authorizer_live", [False, True], ids=["missing", "withdrawn-during-start"])
async def test_native_auxiliary_shell_keeps_its_exact_grant_without_background_jobs(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    authorizer_live: bool,
) -> None:
    """Disabling background jobs does not disable live authorization of named scratch shells."""
    config.background_tool_jobs.enabled = False
    reply = await _room_granted_reply(paths, config, reply)
    coordinator = reply.orchestrator._tool_job_runtime
    backend = _FakeBackend()
    backend.after_listing = lambda: _withdraw_membership(reply)
    client = Mock(side_effect=AssertionError("revoked call reached the runner"))

    route_scratch(monkeypatch, backend)
    monkeypatch.setattr(httpx, "Client", client)
    if authorizer_live:
        coordinator.publish_authorizer()
    try:
        with idle_worker_cleanup_owner(auxiliary_scratch=True), tool_runtime_context(reply):
            build = build_agent(paths, config, reply)
            run = _run_context(reply)
            async with execution_resources(response=True):
                result = await run_tool_call(
                    build.spec.functions["run_worker_command"],
                    {"args": "printf never", "worker": "backend"},
                    run.call_context("named"),
                    middleware=agent_tool_middleware(build),
                )
        if authorizer_live:
            assert "Tool execution is no longer authorized" in result.failure_text
            [worker] = backend.specs
            assert await _retired(backend) == [worker.worker_key]
        else:
            assert "requires a live tool grant" in result.failure_text
            assert not backend.specs
        client.assert_not_called()
    finally:
        coordinator.release_instance()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("approval_rule", [False, True], ids=["auto-approve", "worker-approval-rule"])
@pytest.mark.parametrize("exports", [False, True], ids=["plain", "env"])
async def test_standard_reply_runs_named_worker_through_cli(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
    file_transfer_runner: tuple[str, str],  # noqa: F811 - pytest fixture
    *,
    approval_rule: bool,
    exports: bool,
) -> None:
    """The standard shell CLI offers named workers only when the tool can run without an approval gate."""
    if approval_rule:
        config.tool_approval = ToolApprovalConfig(
            rules=[
                ApprovalRuleConfig(
                    match="run_worker_command",
                    arguments={"worker": "exports-py*"},
                    action="require_approval",
                ),
            ],
        )
    reply = await _room_granted_reply(paths, config, reply)
    reply.orchestrator.agent_cli_registry = running_api
    backend = _FakeBackend()
    route_scratch(monkeypatch, backend)
    ensure = backend.ensure_worker
    endpoint, token = file_transfer_runner

    def reach_runner(spec: WorkerSpec, **kwargs: Any) -> WorkerHandle:  # noqa: ANN401 - backend seam
        return replace(ensure(spec, **kwargs), endpoint=endpoint, auth_token=token)

    monkeypatch.setattr(backend, "ensure_worker", reach_runner)
    flags = "--env SCRATCH_CLI_EXPORT" if exports else ""
    body = 'printf "%s" "$SCRATCH_CLI_EXPORT"' if exports else "printf cli-plain-ok"
    command = f"export SCRATCH_CLI_EXPORT=cli-env-ok; mindroom-agent workers run exports-cli-a {flags} -- '{body}'"
    model = ScriptedModel([calls(tool_call("run_shell_command", "outer", args=command)), answer("Done.")])
    install_model_providers(monkeypatch, {"default": model})
    turn = replace(
        make_turn_context(
            "code",
            session_id=reply.session_id,
            room_id=reply.room_id,
            thread_id=reply.resolved_thread_id,
            requester_id=reply.requester_id,
        ),
        execution_identity=reply.execution_identity,
        supports_native_tool_approval=True,
    )
    coordinator = reply.orchestrator._tool_job_runtime
    coordinator.publish_authorizer()
    try:
        with idle_worker_cleanup_owner(auxiliary_scratch=True), tool_runtime_context(reply):
            await ai_response(turn, paths, config)
        [output] = [message.get_content_string() for message in model.requests[1].messages if message.role == "tool"]
        if approval_rule:
            assert output.startswith("Exit code 255"), output
            assert "Toolkit 'shell' has no function 'run_worker_command'" in output, output
            assert not backend.specs
        else:
            assert not output.startswith("Exit code"), output
            assert ("cli-env-ok" if exports else "cli-plain-ok") in output, output
            [worker] = backend.specs
            assert await _retired(backend) == [worker.worker_key]
    finally:
        coordinator.release_instance()


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api", "enforce_turn_authorization", "library_logging")
@pytest.mark.parametrize("mode", ["standard", "plain-cli", "export-cli"])
@pytest.mark.parametrize("author_becomes_bot", [False, True])
async def test_approved_auxiliary_shell_and_followup_use_the_rebuilt_worker(  # noqa: PLR0915 - native and CLI share the same paused/rebuilt fleet assertions
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    mode: str,
    author_becomes_bot: bool,
) -> None:
    """Recover the exact approved shell and a second shell call in one fresh scratch fleet."""
    minimal = mode != "standard"
    bash_exports = mode == "export-cli"
    author = "@bridge-user:localhost"
    config.authorization.aliases = {reply.requester_id: [author]}
    config.background_tool_jobs.enabled = False
    value = "invented-primary-value"
    bash_value = "invented-bash-export"
    paths = replace(paths, process_env={**paths.process_env, "SCRATCH_APPROVAL_EXPORT": value})
    reply = replace(reply, runtime_paths=paths)
    config.agents["code"].tools = [
        {"shell": {"shell_path_prepend": "/local-only/bin", "extra_env_passthrough": "SCRATCH_APPROVAL_EXPORT"}},
    ]
    config.tool_approval = ToolApprovalConfig(
        rules=[
            ApprovalRuleConfig(
                match="run_shell_command",
                arguments={"args": "printf approved > flag"},
                action="require_approval",
            ),
        ],
    )
    reply = await _room_granted_reply(paths, config, reply)
    origin = replace(
        make_ingress_facts(author, requester_user_id=reply.requester_id),
        physical_sender_is_human=True,
    ).origin
    backend = _FakeBackend()
    route_scratch(monkeypatch, backend)
    posts = []
    runner = replace(paths, storage_root=tmp_path / "runner", process_env={})
    monkeypatch.setattr(
        httpx,
        "Client",
        _recording_client_class(
            captured_calls=posts,
            responder=_runner_routes_responder(runner),
        ),
    )
    initial: dict[str, object] = {"args": "printf approved > flag", "worker": "backend", "resource_profile": "large"}
    initial["pass_env"] = ["SCRATCH_APPROVAL_EXPORT"]
    assert _approval_tool_digest(
        "run_worker_command",
        initial,
        paths,
        toolkit_name="shell",
    ) != _approval_tool_digest(
        "run_worker_command",
        initial | {"pass_env": ["OTHER_EXPORT"]},
        paths,
        toolkit_name="shell",
    )
    followup = {"args": "printf approved" if bash_exports else "cat flag", "worker": "backend"}

    async def suspend(paused: PausedAttempt) -> tuple[RunRequirement, ...]:
        [wait] = paused.requirements
        if wait.tool_execution.tool_args == initial:
            error = ResponsePausedForApproval(paused)
            emit_cli_suspension(error)
            raise error
        return (RunRequirement(replace(wait.tool_execution, confirmed=True)),)

    @asynccontextmanager
    async def resume_cli() -> AsyncIterator[Callable[[PausedAttempt], Awaitable[tuple[RunRequirement, ...]]]]:
        yield suspend

    if minimal:

        async def local_bash(**kwargs: Any) -> ShellRunResult:  # noqa: ANN401
            command = kwargs["argv"][-1]
            if command not in {"cli-initial", "cli-followup"}:
                return await run_foreground(**kwargs)
            owner = shell_cli_owner(reply.orchestrator.agent_cli_registry)
            queued = await owner.operation(
                window=cli_window(),
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="shell",
                    function="run_worker_command",
                    arguments=initial if command == "cli-initial" else followup,
                    stream=bash_exports and command == "cli-initial",
                    worker_env={"SCRATCH_APPROVAL_EXPORT": bash_value}
                    if bash_exports and command == "cli-initial"
                    else None,
                ),
            )
            receipt = await settled_receipt(owner, queued["call_id"])
            assert receipt["status"] == "completed", receipt
            return ShellRunResult(str(receipt["outcome"]))

        monkeypatch.setattr(shell_module, "run_foreground", local_bash)

    if minimal:
        opening = [
            calls(tool_call("bash", call_id, command=f"cli-{call_id}", kill_after=30))
            for call_id in ("initial", "followup")
        ]
    else:
        opening = [
            calls(
                tool_call("run_worker_command", "initial", **initial),
                tool_call("run_worker_command", "followup", **followup),
            ),
        ]
    model = ScriptedModel([*opening, answer("Done.")])
    install_model_providers(monkeypatch, {"default": model})
    turn = replace(
        make_turn_context(
            "code",
            session_id=reply.session_id,
            room_id=reply.room_id,
            thread_id=reply.resolved_thread_id,
            requester_id=reply.requester_id,
        ),
        prompt="Run the named command.",
        execution_identity=reply.execution_identity,
        supports_native_tool_approval=True,
        agent_mode="minimal" if minimal else "standard",
    )
    coordinator = reply.orchestrator._tool_job_runtime
    coordinator.publish_authorizer()
    try:
        with idle_worker_cleanup_owner(auxiliary_scratch=True):
            with (
                tool_runtime_context(replace(reply, cli_approval_handler=suspend)),
                pytest.raises(ResponsePausedForApproval) as raised,
            ):
                await ai_response(turn, paths, config)
            paused = raised.value.paused
            assert not backend.specs
            assert not posts
            assert (paused.cli_call is not None) is minimal
            assert paused.tools[0].tool_args == initial
            plan = await plan_approval_calls(
                identify_approval_tools(paused, default_agent_name="code"),
                config=config,
                runtime_paths=paths,
                requester_id=reply.requester_id,
                toolkit_owners=paused.toolkit_owners,
                room_id=reply.room_id,
                thread_id=reply.resolved_thread_id,
            )
            assert value not in repr((paused, plan))
            assert bash_value not in repr((paused, plan))
            continuation = approval_continuation(
                run_id=paused.run_id,
                session_id=reply.session_id,
                entity_name="code",
                requester_id=reply.requester_id,
                room_id=reply.room_id,
                thread_id=reply.resolved_thread_id,
                turn_id=reply.turn_id,
                state="claimed",
                origin=origin,
                cli_call=paused.cli_call,
                calls=decided_calls(plan.calls, {tool.tool_call_id: True for tool in plan.tools}),
            )
            journal = EventJournalStore.open_sqlite(tmp_path / "approval.sqlite3")
            try:
                principal = journal.principal("code")
                await admit(
                    principal,
                    "$source",
                    room_id=reply.room_id,
                    sender=author,
                    thread_id=reply.resolved_thread_id,
                )
                restored = await paused_for_approval(principal, continuation)
                assert restored is not None
                assert restored.origin == origin
            finally:
                await journal.close()
            live = config.model_copy(update={"bot_accounts": [author]}) if author_becomes_bot else config
            reply.orchestrator.config = live
            support = _reply_support(
                BotRuntimeState(orchestrator=reply.orchestrator, client=AsyncMock(rooms={})),
                reply,
            )
            rebuilt = support.build_turn_context(
                reply.target,
                user_id=restored.requester_id,
                source_envelope=MessageEnvelope(
                    "$source",
                    reply.target,
                    "Run the named command.",
                    (),
                    (),
                    "code",
                    origin=restored.origin,
                ),
                turn_id=restored.turn_id,
            )
            # Approval resumes have no inherited turn context.
            continuation_run = approval_executor(live, paths).continue_run(
                restored,
                paused_answer=PausedAnswer(text=paused.response_text, tool_trace=paused.tool_trace),
                tool_context=replace(rebuilt, _matrix_reply_available=True),
                quiet=False,
                progress=None,
                system_enrichment_items=(),
                cli_approval_scope=resume_cli() if minimal else None,
            )
            result = await continuation_run
    finally:
        coordinator.release_instance()
    assert isinstance(result, CompletedApprovalRun), (
        [tool.tool_args for tool in result.tools],
        len(model.requests),
        len(posts),
    )
    assert value not in caplog.text
    assert bash_value not in caplog.text
    if bash_exports:
        # The saved call must not substitute the primary's value for the ended Bash export.
        [(_, body)] = posts
        assert body["kwargs"]["args"] == "printf approved"
        assert not body["execution_env"]
        assert "scratch_exports" not in body
        recovery_notes = [
            str(message.content)
            for request in model.requests
            for message in request.messages
            if "Exact saved tool" in str(message.content)
        ]
        assert any("is not set." in note for note in recovery_notes), recovery_notes
        assert paused.cli_call is not None
        assert paused.cli_call["uses_bash_exports"] is True
        [worker] = backend.specs
        assert await _retired(backend) == [worker.worker_key]
        return
    assert len(posts) == 2, result.response_text
    first, second = backend.specs
    assert first == second
    assert first.resource_profile == "large"
    assert first.sandbox == WorkerSandboxConfig()
    assert not first.private_agent_names
    assert first.state_scope_worker_key == "v1:default:user_agent:~@alice:example.org:code"
    assert config.resolve_agent("code").policy.effective_execution_scope == "shared"
    assert all(body["sandbox"] and body["base_dir"] is None for _, body in posts)
    assert posts[0][1]["scratch_exports"] == {"SCRATCH_APPROVAL_EXPORT": value}
    assert "scratch_exports" not in posts[1][1]
    assert all(not body["execution_env"] for _, body in posts)
    assert "uses_bash_exports" not in (paused.cli_call or {})
    assert "/local-only/bin" not in repr(posts)
    assert "approved" in str(model.requests[-1].messages[-1].content)
    if minimal:
        assert "mindroom-agent workers run NAME -- COMMAND" in system_text(model.requests[-1].messages)
    else:
        shell = next(tool for tool in model.requests[-1].tools if tool.name == "run_worker_command")
        assert "worker" in shell.parameters["properties"]
    assert await _retired(backend) == [first.worker_key]
