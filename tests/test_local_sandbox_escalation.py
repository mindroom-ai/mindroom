"""The unsandboxed shell is a one-shot approval, never an automatic or unattended tool."""

from __future__ import annotations

import sys
from dataclasses import replace
from datetime import timedelta
from typing import TYPE_CHECKING

import pytest

from mindroom.agent_cli.lifetime import response_cli_lifetime
from mindroom.agent_cli.minimal_mode_preflight import minimal_mode_problems, minimal_subagent_candidates
from mindroom.agent_cli.shell_access import minimal_shell_problems
from mindroom.agents import _apply_tool_approval_capability, _is_schedulable_gated_function
from mindroom.approval.auto_approve_windows import start_auto_approve
from mindroom.approval.response import plan_approval_calls, publish_generation, timed_grant_operation
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.manager import get_runtime_credentials_manager, save_scoped_credentials
from mindroom.event_journal.approval_calls import ApprovalDecision
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.store import EventJournalStore
from mindroom.message_target import MessageTarget
from mindroom.response_sources import ResponseSources
from mindroom.tool_jobs.control import JobControl, job_control_context
from mindroom.tool_jobs.execution import approval_can_run_as_job
from mindroom.tool_system.agent_tool_calls import AgentToolCallStep, AgentToolCallWaiting, execute_agent_tool_call
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.tool_access import ToolKey
from mindroom.tool_system.tool_function import EXPLICIT_CONFIRMATION_APPROVAL_TYPE, ToolGate, ToolOutcome
from mindroom.tool_system.toolkits import adapt_toolkit, toolkit_function, toolkit_function_names
from mindroom.tools.shell import shell_tools
from tests.approval_card_helpers import pending_card
from tests.approval_continuation_helpers import approval_continuation
from tests.minimal_agent_fixtures import agent_cli_api  # noqa: F401 - pytest fixture.
from tests.reply_span_helpers import paused_for_approval
from tests.runtime_fakes import ready_runtime
from tests.test_agent_cli_authority import _bound_owner, _runtime_context
from tests.test_agent_cli_authority import _catalog as _response_catalog
from tests.test_agent_tool_calls import _catalog
from tests.test_tool_approval_grants import _approve, _manager

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.shell.local_sandbox import LocalSandboxMode
    from mindroom.tool_system.tool_function import AdaptedToolkit

_REQUESTER = "@human:test"
_ROOM = "!room:test"
_THREAD = "$thread"
_SHELL = "run_shell_command"
_ESCALATE = "run_unsandboxed_shell_command"
_KEY = ToolKey("shell", _ESCALATE)


@pytest.mark.parametrize(
    ("mode", "routed", "inside", "resumable", "offered"),
    [
        ("off", False, False, True, False),
        ("read_only", True, False, True, False),
        ("read_only", False, True, True, False),
        ("read_only", False, False, False, False),
        ("workspace_write", False, False, True, True),
    ],
)
def test_escalation_visibility(
    tmp_path: Path,
    mode: LocalSandboxMode,
    routed: bool,
    inside: bool,
    resumable: bool,
    offered: bool,
) -> None:
    """Only locally sandboxed, resumable turns offer an escalation."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"MINDROOM_SANDBOX_RUNNER_MODE": "true"} if inside else {},
    )
    toolkit = shell_tools()(base_dir=tmp_path, local_sandbox=mode, runtime_paths=paths, runs_in_worker=routed)
    adapted = adapt_toolkit(toolkit, key="shell")
    governed = _apply_tool_approval_capability(
        adapted,
        toolkit,
        Config(),
        tools=builtin_tool_registry(),
        registered_tool_name="shell",
        resumable=resumable,
        approvals_as_jobs=True,
    )
    assert (_ESCALATE in {f.name for f in governed.functions}) == offered
    normal = next(f for f in governed.functions if f.name == _SHELL)
    assert (_ESCALATE in (normal.description or "")) == (mode != "off" and not routed and not inside)
    disabled = shell_tools()(local_sandbox=mode, runtime_paths=paths, all=False, enable_run_shell_command=False)
    assert toolkit_function_names(disabled) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["run_shell_command", _ESCALATE])
async def test_shell_tools_reject_the_removed_argument(tmp_path: Path, name: str) -> None:
    """An old call fails argument validation before it can launch a command."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    toolkit = shell_tools()(
        base_dir=tmp_path,
        local_sandbox="read_only",
        runtime_paths=paths,
        allow_without_worker=True,
    )
    function = toolkit_function(toolkit, name)
    assert function is not None
    assert "kill_after" in function.parameters["properties"]
    assert "timeout" not in function.parameters["properties"]
    arguments: dict[str, object] = {"args": "echo hi", "timeout": 1}
    if name == _ESCALATE:
        arguments["justification"] = "Example host command."
    with pytest.raises(ValueError, match=r"timeout\n  Unexpected keyword argument"):
        await function.entrypoint(**arguments)


@pytest.mark.asyncio
async def test_escalation_rejects_blank_justification(tmp_path: Path) -> None:
    """Even a call that reached the tool's body must say why it needs host access."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    toolkit = shell_tools()(
        base_dir=tmp_path,
        local_sandbox="read_only",
        runtime_paths=paths,
        allow_without_worker=True,
    )
    function = toolkit_function(toolkit, _ESCALATE)
    assert function is not None
    result = await function.entrypoint(args=["true"], justification=" \n")
    assert isinstance(result, ToolOutcome)
    assert "non-blank justification" in result.content


@pytest.mark.asyncio
async def test_each_escalation_asks_even_with_an_auto_approve_window(  # noqa: PLR0915 - publish and settle two real cards.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the normal pause planner, durable Matrix cards, and prepared-call continuation to run one approved command."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    toolkit = shell_tools()(
        base_dir=tmp_path,
        local_sandbox="read_only",
        runtime_paths=paths,
        allow_without_worker=True,
    )
    catalog = await _catalog(tmp_path, [replace(adapt_toolkit(toolkit), name="shell")])
    binding = await catalog.bind(_KEY)
    assert binding.function.gate is ToolGate.CONFIRM
    assert binding.function.require_explicit_approval
    assert not binding.function.offer_background_after
    assert not approval_can_run_as_job(binding.function, toolkit)
    assert not _is_schedulable_gated_function(binding.function)
    journal = EventJournalStore.open_sqlite(tmp_path / "approvals.sqlite3")
    manager = _manager(journal, tmp_path)
    monkeypatch.setattr("mindroom.approval.manager._MANAGER", manager)
    responder = journal.principal("agent@code")
    config = Config()
    start_auto_approve(paths, room_id=_ROOM, thread_id=_THREAD, requester_id=_REQUESTER, duration=timedelta(minutes=30))
    target = MessageTarget(
        room_id=_ROOM,
        source_thread_id=_THREAD,
        resolved_thread_id=_THREAD,
        reply_to_event_id=None,
        session_id="session",
    )
    marker = tmp_path / "needs-unsandboxed-write"
    args: dict[str, object] = {
        "args": [sys.executable, "-c", "import pathlib, sys; pathlib.Path(sys.argv[1]).touch()", str(marker)],
        "justification": "Writing this one host file is necessary for the test.",
        "kill_after": 20,
    }
    try:
        waiting = []
        for call_id in ("first", "second"):
            [step] = [event async for event in execute_agent_tool_call(binding, call_id, args)]
            assert isinstance(step, AgentToolCallWaiting)
            waiting.append(step.requirement)
            tool = step.requirement.tool_execution
            assert tool.approval_type == EXPLICIT_CONFIRMATION_APPROVAL_TYPE
            plan = await plan_approval_calls(
                ((tool, "code"),),
                config=config,
                runtime_paths=paths,
                requester_id=_REQUESTER,
                toolkit_owners={("code", _ESCALATE): "shell"},
                room_id=_ROOM,
                thread_id=_THREAD,
            )
            assert plan.calls[0].decision is None
            assert timed_grant_operation(config, tool, plan.calls[0], tools=builtin_tool_registry()) is None
            source = "$source-" + call_id
            await responder.admit(
                InboundEvent(
                    event_id=source,
                    room_id=_ROOM,
                    thread_id=_THREAD,
                    kind=EventKind.MESSAGE,
                    event_class=EventClass.ACTIONABLE,
                    sender=_REQUESTER,
                    origin_server_ts=1000,
                    source={"type": "m.room.message", "content": {"msgtype": "m.text", "body": "run"}},
                ),
            )
            continuation = await paused_for_approval(
                responder,
                approval_continuation(
                    approval_id=call_id,
                    run_id="run-" + call_id,
                    session_id="session",
                    entity_name="code",
                    room_id=_ROOM,
                    requester_id=_REQUESTER,
                    response_event_id="$waiting-" + call_id,
                    sources=ResponseSources((source,), (source,)),
                    calls=plan.calls,
                    state="waiting",
                    runtime_generation="runtime",
                ),
            )
            assert continuation is not None
            await publish_generation(
                continuation,
                plan,
                config=config,
                runtime_paths=paths,
                store=responder.approvals,
                target=target,
                retry_sources=lambda _room, _sources: None,
                failure_reason="card publication failed",
            )
            card = await pending_card(manager.cards.approvals, room_id=_ROOM, card_event_id=f"${call_id}-0-0")
            assert card is not None
            assert card.explicit_confirmation
            assert not card.offers_timed_approval
        assert not marker.exists()
        assert await manager.pending_card_event_ids(room_id=_ROOM, thread_id=_THREAD, approver_user_id=_REQUESTER) == ()
        assert not (await _approve(manager, "$first-0-0", seconds=600)).consumed
        assert (await _approve(manager, "$first-0-0", seconds=None)).consumed
        first = await responder.approvals.approval_continuation("first")
        second = await responder.approvals.approval_continuation("second")
        assert first is not None
        assert first.calls[0].decision is ApprovalDecision.APPROVED
        assert second is not None
        assert second.calls[0].decision is None
        waiting[0].confirm()
        completed = [event async for event in execute_agent_tool_call(binding, "first", args, requirement=waiting[0])]
        step = completed[-1]
        assert isinstance(step, AgentToolCallStep)
        assert step.kind == "completed"
        assert not step.call.is_error
        assert marker.exists()
    finally:
        await manager.shutdown()
        await journal.close()


def test_minimal_mode_explains_local_sandbox_incompatibility(tmp_path: Path) -> None:
    """Minimal Bash relies on the primary CLI grant, which a local sandbox must not receive."""
    config = Config.model_validate(
        {
            "defaults": {"allow_shell_without_worker": True},
            "agents": {"code": {"display_name": "Code", "tools": [{"shell": {"local_sandbox": "read_only"}}]}},
        },
    )
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    assert minimal_shell_problems(config, paths, "code") == [
        "Use standard mode: a local OS-sandboxed shell cannot run minimal Bash.",
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("scoped_mode", ["off", "workspace_write"])
async def test_minimal_uses_scoped_settings_for_discovery_preflight_and_turn_grant(
    tmp_path: Path,
    scoped_mode: LocalSandboxMode,
) -> None:
    """The launch must not re-read the dashboard's global sandbox setting after scoped preflight."""
    runtime = _runtime_context(tmp_path)
    config, paths = runtime.config, runtime.runtime_paths
    config.agents["helper"] = AgentConfig(
        display_name="Helper",
        tools=["shell"],
        worker_scope="user",
        worker_tools=[],
    )
    config.defaults.allow_shell_without_worker = True
    config.defaults.worker_grantable_credentials = ["shell"]
    manager = get_runtime_credentials_manager(paths)
    global_mode = "workspace_write" if scoped_mode == "off" else "off"
    manager.save_credentials("shell", {"local_sandbox": global_mode})
    save_scoped_credentials(
        "shell",
        {"local_sandbox": scoped_mode},
        credentials_manager=manager,
        worker_target=runtime.resolve_worker_target(),
        primary_built_tool=True,
    )
    problem = "Use standard mode: a local OS-sandboxed shell cannot run minimal Bash."
    identity = runtime.execution_identity
    caller = replace(identity, agent_name="caller")
    assert minimal_shell_problems(config, paths, "helper") == ([problem] if global_mode != "off" else [])
    assert minimal_mode_problems(config, paths, "helper", identity) == ([problem] if scoped_mode != "off" else [])
    assert minimal_subagent_candidates(config, paths, ["helper"], caller) == (
        ["helper"] if scoped_mode == "off" else []
    )
    catalog = _response_catalog(replace(runtime, orchestrator=ready_runtime(config, paths)))
    async with response_cli_lifetime() as lifetime:
        if scoped_mode == "off":
            owner = _bound_owner(catalog, lifetime, tmp_path)
            assert owner.shell_env is not None
        else:
            with pytest.raises(RuntimeError, match="Use standard mode"):
                _bound_owner(catalog, lifetime, tmp_path)


@pytest.mark.asyncio
async def test_job_hides_escalation_after_configured_include_tools_are_built(tmp_path: Path) -> None:
    """Honor the authored include list without dropping the ordinary shell from managed subagents."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    config = Config.model_validate({"defaults": {"allow_shell_without_worker": True}})
    tools = builtin_tool_registry()

    def build() -> AdaptedToolkit:
        toolkit = get_tool_by_name(
            "shell",
            paths,
            tools=tools,
            worker_target=None,
            runs_in_worker=False,
            runtime_config=config,
            tool_config_overrides={"local_sandbox": "read_only", "include_tools": [_SHELL, _ESCALATE]},
            tool_init_overrides={"base_dir": tmp_path},
        )
        assert toolkit_function_names(toolkit) == (_SHELL, _ESCALATE)
        return _apply_tool_approval_capability(
            adapt_toolkit(toolkit, key="shell"),
            toolkit,
            config,
            tools=tools,
            registered_tool_name="shell",
            resumable=True,
            approvals_as_jobs=True,
        )

    shell, escalate = build().functions
    assert (shell.name, escalate.name) == (_SHELL, _ESCALATE)
    with job_control_context(JobControl()):
        [job_shell] = build().functions
        assert job_shell.name == _SHELL
        assert _ESCALATE not in (job_shell.description or "")
        outcome = await escalate.entrypoint(args=["true"], justification="A retained binding must still refuse.")
    assert isinstance(outcome, ToolOutcome)
    assert "only inline" in outcome.content
