"""Offline approvals cannot dispatch with a changed or rejected Ultra login."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from mindroom.agent_cli.protocol import ToolCallOperation
from mindroom.agent_cli.session import TurnToolRegistry
from mindroom.ai import ai_response
from mindroom.config.main import Config
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision, approval_arguments_digest
from mindroom.headless import run_turn
from mindroom.llm.errors import AuthenticationFailed, ProviderUnavailable
from mindroom.llm.provider import ModelIdentity, complete
from mindroom.providers import registry
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt, apply_exact_approval_decisions
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.delegation_helpers import (
    approval_calls_for,
    approval_executor,
    registered_report_tool,
    respond,
    resume,
    turn_tool_context,
)
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.identity_helpers import entity_ids
from tests.minimal_agent_fixtures import agent_cli_api as agent_cli_api  # noqa: PLC0414 - pytest fixture
from tests.minimal_agent_fixtures import cli_window, install_scripted_shell, settled_receipt, shell_cli_owner
from tests.providers.test_gemini_ultra_journey import _IDENTITY, _REQUEST, _finished, _step
from tests.providers.test_gemini_ultra_journey import journey as journey  # noqa: PLC0414 - pytest fixture
from tests.providers.test_gemini_ultra_journey import offline as offline  # noqa: PLC0414 - pytest fixture
from tests.support.turn_mocks import make_turn_context

if TYPE_CHECKING:
    from mindroom.headless import HeadlessApprovalRequest
    from mindroom.llm.runs import RunRequirement
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from tests.providers.test_gemini_ultra_journey import _Journey


async def _fail_refresh(
    offline: _Journey,
    config: Config,
    identity: ToolExecutionIdentity,
) -> None:
    """A transient refresh failure before an approval must leave the saved login available."""
    provider = registry.build_model_provider(config, offline.paths, "default", execution_identity=identity)
    offline.now += 120
    offline.refresh_error = (503, "temporarily_unavailable")
    with pytest.raises(ProviderUnavailable):
        await complete(provider, _REQUEST)
    assert offline.cli("status").output == "Signed in locally.\n"
    offline.refresh_error = None
    assert offline.token_posts == ["authorization_code", "refresh_token"]
    assert len(offline.bodies) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [None, "login", "paid", "rejected_refresh", "transient_refresh"])
async def test_matrix_approval_is_pinned_to_the_ultra_route_and_login(
    offline: _Journey,
    monkeypatch: pytest.MonkeyPatch,
    change: str | None,
) -> None:
    """Resume the persisted tool call only with its original model and login, including its result in replay."""
    paths = offline.paths
    config = Config.model_validate(
        {
            "models": offline.config.models,
            "agents": {"test": {"display_name": "Test", "model": "default", "tools": ["report"]}},
            "administrators": offline.config.administrators,
            "defaults": {"tools": []},
            "memory": {"backend": "none"},
            "background_tool_jobs": {"enabled": False},
            "tool_approval": {"rules": [{"match": "write_report", "action": "require_approval"}]},
        },
    )
    identity = replace(
        _IDENTITY,
        channel="matrix",
        room_id="!room:localhost",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session",
    )
    entity_ids(config, paths)
    offline.refresh_expires = None
    offline.login()
    offline.response_frames = [
        *_step(0, "function_call", name="write_report", id="report_call", arguments={}),
        _finished("requires_action"),
    ]

    with registered_report_tool() as report:
        paused = await respond("test", "Write a report", config=config, runtime_paths=paths, identity=identity)
        assert isinstance(paused, PausedAttempt)
        approvals = approval_calls_for(paused, default_agent="test", toolkit_names={"write_report": "report"})
        assert len(offline.bodies) == 1
        assert report.written == []

        paid = ScriptedModel([answer("Paid response")], identity=ModelIdentity(provider="Google", id="gemini-4-neon"))
        if change == "paid":
            config = config.model_copy(update={"models": config.models | {"default": config.models["paid"]}})
            monkeypatch.setattr(registry, "_build_adapter", lambda *_args, **_kwargs: paid)
        elif change == "login":
            assert offline.cli("logout").exit_code == 0
            offline.login()
        elif change == "rejected_refresh":
            offline.now += 120
            offline.refresh_error = (400, "invalid_grant")
            assert offline.token_posts == ["authorization_code"]
        elif change == "transient_refresh":
            await _fail_refresh(offline, config, identity)
        offline.response_frames = [*_step(0, "model_output", {"type": "text", "text": "Report done."}), _finished()]

        async def resume_report() -> CompletedApprovalRun | PausedAttempt:
            return await resume(
                approval_executor(config, paths),
                paused,
                approvals,
                agent_name="test",
                config=config,
                runtime_paths=paths,
                identity=identity,
                decisions={"report_call": True},
            )

        if change in {"login", "paid", "rejected_refresh"}:
            error = "Reconnect" if change == "rejected_refresh" else "start a new turn"
            with pytest.raises(AuthenticationFailed, match=error):
                await resume_report()
            assert report.written == []
            assert not paid.requests
            assert len(offline.bodies) == 1
            if change == "rejected_refresh":
                assert offline.token_posts == ["authorization_code", "refresh_token"]
                assert offline.cli("status").output == "Not signed in.\n"
                with pytest.raises(AuthenticationFailed, match="Reconnect"):
                    registry.build_model_provider(config, paths, "default", execution_identity=identity)
        else:
            result = await resume_report()
            assert isinstance(result, CompletedApprovalRun)
            assert report.written == ["written"]
            assert len(offline.bodies) == 2
            assert any(step.get("call_id") == "report_call" for step in offline.bodies[-1]["input"])


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [None, "logout", "relogin"])
async def test_headless_approval_uses_the_login_that_proposed_the_call(
    offline: _Journey,
    monkeypatch: pytest.MonkeyPatch,
    change: str | None,
) -> None:
    """The public headless callback can approve only while the original Ultra login remains usable."""
    monkeypatch.setattr("mindroom._headless_config.resolve_runtime_paths", lambda **_kwargs: offline.paths)
    config = {
        "models": offline.config.models,
        "agents": {"test": {"display_name": "Test", "model": "default", "tools": ["report"]}},
        "administrators": offline.config.administrators,
        "defaults": {"tools": []},
        "memory": {"backend": "none"},
        "background_tool_jobs": {"enabled": False},
        "tool_approval": {"rules": [{"match": "write_report", "action": "require_approval"}]},
    }
    offline.login()
    offline.response_frames = [
        *_step(0, "function_call", name="write_report", id="report_call", arguments={}),
        _finished("requires_action"),
    ]
    proposed: list[str] = []

    def approve(request: HeadlessApprovalRequest) -> bool:
        proposed.append(request.tool_name)
        if change is not None:
            assert offline.cli("logout").exit_code == 0
            if change == "relogin":
                offline.login()
        offline.response_frames = [*_step(0, "model_output", {"type": "text", "text": "Report done."}), _finished()]
        return True

    with registered_report_tool() as report:
        result = await run_turn(config, agent="test", prompt="Write a report", on_approval=approve)
        assert proposed == ["write_report"]
        if change is None:
            assert report.written == ["written"]
            assert result.text == "Report done."
            assert len(offline.bodies) == 2
        else:
            assert not report.written
            assert result.failed
            assert len(offline.bodies) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("change", [None, "logout", "relogin", "paid", "rejected_refresh"])
async def test_in_place_cli_approval_rechecks_the_ultra_route_and_login(
    offline: _Journey,
    monkeypatch: pytest.MonkeyPatch,
    change: str | None,
) -> None:
    """A CLI call approved inside a still-running Bash cannot outlive the route or login that proposed it."""
    config = Config.model_validate(
        {
            "models": offline.config.models,
            "agents": {"test": {"display_name": "Test", "tools": ["shell", "report"]}},
            "administrators": offline.config.administrators,
            "defaults": {"tools": [], "allow_shell_without_worker": True},
            "memory": {"backend": "none"},
            "background_tool_jobs": {"enabled": False},
            "tool_approval": {"rules": [{"match": "write_report", "action": "require_approval"}]},
        },
    )
    paths = offline.paths
    identity = replace(
        _IDENTITY,
        channel="matrix",
        room_id="!room:localhost",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session",
    )
    entity_ids(config, paths)
    offline.login()
    offline.response_frames = [
        *_step(0, "function_call", name="bash", id="parent", arguments={"command": "scripted parent"}),
        _finished("requires_action"),
    ]
    cli_registry = TurnToolRegistry()
    orchestrator = SimpleNamespace(config=config, agent_cli_registry=cli_registry, budgets=None)
    receipts: list[dict[str, object]] = []

    async def run_shell_command(args: str) -> str:
        assert args == "scripted parent"
        owner = shell_cli_owner(cli_registry)
        call_id = uuid4()
        await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=call_id,
                toolkit="report",
                function="write_report",
                arguments={},
            ),
        )
        receipt = await settled_receipt(owner, str(call_id))
        receipts.append(receipt)
        return str(receipt["outcome"])

    async def approve(paused: PausedAttempt) -> tuple[RunRequirement, ...]:
        [tool] = paused.tools
        assert not report.written
        assert len(offline.bodies) == 1
        if change in {"logout", "relogin"}:
            assert offline.cli("logout").exit_code == 0
            if change == "relogin":
                offline.login()
        elif change == "paid":
            models = config.models | {"default": config.models["paid"]}
            orchestrator.config = config.model_copy(update={"models": models})
        elif change == "rejected_refresh":
            offline.now += 120
            offline.refresh_error = (400, "invalid_grant")
        offline.response_frames = [*_step(0, "model_output", {"type": "text", "text": "Report done."}), _finished()]
        approval = ApprovalCall(
            tool.tool_call_id,
            tool.tool_name,
            "test",
            expires_at_ns=2**62,
            decision=ApprovalDecision.APPROVED,
            toolkit_name="report",
            arguments_digest=approval_arguments_digest(tool.tool_args),
            human_approval_required=True,
        )
        return tuple(apply_exact_approval_decisions(paused.requirements, (approval,)))

    turn = replace(
        make_turn_context(
            "test",
            session_id="session",
            requester_id=identity.requester_id,
            room_id=identity.room_id,
            thread_id=identity.thread_id,
            correlation_id="turn",
        ),
        prompt="Write a report",
        execution_identity=identity,
        agent_mode="minimal",
        supports_native_tool_approval=True,
    )
    install_scripted_shell(monkeypatch, run_shell_command)
    with registered_report_tool() as report:
        runtime = replace(
            turn_tool_context(config, paths, identity),
            orchestrator=orchestrator,
            membership_turn_id="turn",
            cli_approval_handler=approve,
        )
        with tool_runtime_context(runtime):
            result = await ai_response(turn, paths, config)
        [receipt] = receipts
        if change is None:
            assert result.text.endswith("Report done.")
            assert receipt["status"] == "completed", receipt["outcome"]
            assert report.written == ["written"]
            assert len(offline.bodies) == 2
        else:
            assert report.written == []
            assert receipt["status"] == "cancelled"
            assert ("Reconnect" if change == "rejected_refresh" else "start a new turn") in str(receipt["outcome"])
            assert len(offline.bodies) == 1
