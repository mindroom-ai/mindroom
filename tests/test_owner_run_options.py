"""Owner tools reserve their names locally; completion is a durable native receipt."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.agent_cli.cli_shell_window import cli_callable
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools.code_mode import code_mode_callable
from mindroom.goal_mode import GOAL_INSTRUCTIONS
from mindroom.history.request_messages import TurnMessages
from mindroom.history.run_checkpoint import recover_interrupted_turn
from mindroom.history.types import HistoryScope
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord, ToolExecution
from mindroom.owner_run_options import (
    OwnerRun,
    OwnerRunOption,
    can_offer_goal_start,
    owner_run_metadata,
    resolve_owner_run,
    restore_owner_run,
    resume_owner_run,
)
from mindroom.run_metadata_keys import MATRIX_EVENT_ID_METADATA_KEY, OWNER_RUN_METADATA_KEY
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.owner_tools import tool_output_offer
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.tool_function import ToolGate
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.turn_origin import TurnIntent
from tests.access_schema_support import with_current_room_member_access
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.goal_helpers import goal_context
from tests.scripted_agent_helpers import registered_toolkit
from tests.support.sessions import seed_session
from tests.support.turn_inputs import message_origin
from tests.support.turn_mocks import install_model_providers
from tests.test_agent_turn_runtime import SESSION_ID, _reply, _stream
from tests.test_tool_offer_boundaries import _build

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.worker_routing import ExecutionChannel


_OWNER = OwnerRun(OwnerRunOption.GOAL, "$rerun")


@pytest.mark.parametrize(
    ("channel", "intent", "depth", "native", "owner", "expected"),
    [
        ("matrix", TurnIntent.USER_MESSAGE, 0, True, None, True),
        ("matrix", TurnIntent.ROUTER_HANDOFF, 0, True, None, True),
        ("matrix", TurnIntent.USER_MESSAGE, 1, True, None, False),
        ("matrix", TurnIntent.USER_MESSAGE, 0, False, None, False),
        ("matrix", TurnIntent.MANAGED_MESSAGE, 0, True, None, False),
        ("matrix", TurnIntent.SCHEDULED_FIRE, 0, True, None, False),
        ("matrix", TurnIntent.EXTERNAL_TRIGGER, 0, True, None, False),
        ("matrix", TurnIntent.JOB_FOLLOW_UP, 0, True, None, False),
        ("matrix", TurnIntent.USER_MESSAGE, 0, True, _OWNER, False),
        ("matrix", TurnIntent.USER_MESSAGE, 0, True, replace(_OWNER, fulfilled=True), False),
        ("mcp", TurnIntent.USER_MESSAGE, 0, True, None, False),
        ("headless", TurnIntent.USER_MESSAGE, 0, True, None, False),
        ("openai_compat", TurnIntent.USER_MESSAGE, 0, True, None, False),
    ],
)
def test_goal_proposals_are_only_for_human_owned_matrix_replies(
    tmp_path: Path,
    channel: ExecutionChannel,
    intent: TurnIntent,
    depth: int,
    *,
    native: bool,
    owner: OwnerRun | None,
    expected: bool,
) -> None:
    """Detached and synthetic turns cannot ask the user to enter goal mode."""
    origin = replace(message_origin(), intent=intent)
    identity = ToolExecutionIdentity(channel, "code", origin.requester_id, None, None, None, None)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    assert (
        can_offer_goal_start(
            Config(),
            paths,
            owner_run=owner,
            delegation_depth=depth,
            supports_native_tool_approval=native,
            execution_identity=identity,
            origin=origin,
            requester_id=origin.requester_id,
        )
        is expected
    )


def test_only_the_goal_owner_displaces_an_equally_named_native_plugin_function(tmp_path: Path) -> None:
    """Reservation affects only the one function, and only on the run that owns the goal."""

    class PluginGoal(Toolkit):
        def __init__(self) -> None:
            super().__init__(name="plugin_goal", tools=[self.complete_goal, self.plugin_goal_status])

        def complete_goal(self) -> str:
            return "ordinary plugin result"

        def plugin_goal_status(self) -> str:
            return "ordinary plugin status"

    offers = resolve_owner_run(_OWNER).owner_tool_offers
    [completion] = offers
    [native] = completion.toolkit.functions
    with registered_toolkit("plugin_goal", PluginGoal):
        tools = {"tools": ["plugin_goal"]}
        standard = _build(tmp_path, tools, owner_tool_offers=offers)
        assert standard.spec.functions["complete_goal"].entrypoint is native.entrypoint
        assert standard.spec.functions["plugin_goal_status"].registered_toolkit == "plugin_goal"
        for scope in ({"owner_tool_offers": ()}, {"owns_run_tools": False}, {"delegation_depth": 1}):
            build = _build(tmp_path, tools, **({"owner_tool_offers": offers} | scope))
            assert build.spec.functions["complete_goal"].registered_toolkit == "plugin_goal"
            assert build.spec.functions["complete_goal"].entrypoint() == "ordinary plugin result"


def test_native_only_tools_are_excluded_from_both_nested_surfaces() -> None:
    """The real completion is a direct function, unlike scoped lookup; Monty has extra exclusions."""
    tools = builtin_tool_registry()
    effects = resolve_owner_run(_OWNER)
    [completion] = effects.owner_tool_offers
    [direct] = completion.project().functions
    assert direct.name == "complete_goal"
    assert direct.registered_toolkit is None
    assert direct.direct_only
    assert direct.owner_run_option == OwnerRunOption.GOAL
    assert not direct.stop_after_call
    assert not direct.offer_background_after
    assert not direct.offer_output_path
    assert not direct.allow_output_files
    assert completion.minimal_wire_policy == "always"
    assert direct.parameters == {
        "type": "object",
        "properties": {
            "status": {"anyOf": [{"type": "string", "enum": ["achieved", "partial", "blocked"]}, {"type": "null"}]},
        },
        "required": [],
        "additionalProperties": False,
    }
    [instruction] = effects.transient_enrichment
    assert instruction.text == GOAL_INSTRUCTIONS
    assert "complete_goal" in instruction.text
    assert instruction.minimal_required
    assert instruction.cache_policy == "volatile"
    assert not instruction.persist
    [lookup] = tool_output_offer().project().functions
    for function, nested in ((direct, False), (lookup, True), (replace(lookup, gate=ToolGate.POLICY), False)):
        assert cli_callable(function) is nested
        assert code_mode_callable(function, tools=tools) is nested
    # Monty has additional exclusions that the standard CLI does not inherit.
    shell = replace(lookup, registered_toolkit="shell", name="run_shell_command")
    assert cli_callable(shell)
    assert not code_mode_callable(shell, tools=tools)


def test_only_a_successful_native_owner_call_discharges_the_obligation() -> None:
    """Prose, a same-named configured call, a failed or unfinished call, and a member receipt cannot count."""
    metadata = owner_run_metadata({"other": 1}, _OWNER)
    plain = ToolExecution(tool_call_id="same-name", tool_name="complete_goal", is_error=False)
    failed = replace(
        plain,
        tool_call_id="failed",
        owner_run_option="goal",
        is_error=True,
        tool_args={"status": "achieved"},
    )
    pending = replace(failed, tool_call_id="pending", is_error=None)
    receipt = replace(plain, tool_call_id="native", owner_run_option="goal")
    member = RunRecord(run_id="member", parent_run_id="leader", metadata=metadata, tools=[receipt])
    record = TeamRunRecord(
        run_id="leader",
        team_id="team",
        metadata=metadata,
        content="Already done.",
        tools=[plain, failed, pending],
        member_responses=[member],
    )
    assert restore_owner_run(member) is None
    assert restore_owner_run(record) == _OWNER
    assert resolve_owner_run(restore_owner_run(record)).owner_tool_offers
    latest = replace(receipt, tool_call_id="latest", tool_args={"status": "blocked"})
    record = replace(record, tools=[receipt, latest, plain, failed, pending])
    restored = restore_owner_run(TeamRunRecord.from_dict(record.to_dict()))
    assert restored == replace(_OWNER, fulfilled=True, goal_status="blocked", goal_action="complete")
    assert not resolve_owner_run(restored).owner_tool_offers
    assert owner_run_metadata(metadata, None) == {"other": 1}
    assert restore_owner_run(replace(record, metadata={OWNER_RUN_METADATA_KEY: {"option": "plugin"}})) is None


def test_restart_recovers_fulfillment_only_for_the_same_invocation(store: ConversationStore) -> None:
    """Match the persisted invocation even when the rerun only links the old source."""
    scope = HistoryScope(kind="agent", scope_id="code")
    ordinary = replace(_OWNER, invocation="$original")
    accepted = replace(_OWNER, objective="Check the deployment.")
    # A reaction rerun keeps the original event as its history source, not the synthetic rerun ID.
    rows = [
        RunRecord(
            run_id=f"{owner.invocation}-{index}",
            agent_id=scope.scope_id,
            session_id="session",
            status=RunStatus.completed,
            metadata=owner_run_metadata({MATRIX_EVENT_ID_METADATA_KEY: "$original"}, owner),
            tools=[
                ToolExecution(
                    tool_call_id="native",
                    tool_name="complete_goal",
                    is_error=False,
                    owner_run_option="goal",
                ),
            ]
            if index < 2
            else [],
        )
        for index, owner in enumerate((ordinary, _OWNER, accepted))
    ]

    seed_session(store, ConversationSession(session_id="session", kind="agent", owner_id=scope.scope_id, runs=rows))
    replay = recover_interrupted_turn(
        store,
        "session",
        scope,
        {"$rerun"},
        natively=False,
        owner_run_invocation=_OWNER.invocation,
    )
    assert replay.attempts == ["$rerun-1", "$rerun-2"]
    assert replay.owner_run == replace(accepted, fulfilled=True, goal_action="complete")
    edit = recover_interrupted_turn(
        store,
        "session",
        scope,
        {"$original", "$edit"},
        natively=False,
        owner_run_invocation="$edit",
    )
    assert edit.owner_run is None


@pytest.mark.asyncio
async def test_model_switch_carries_fulfillment_to_a_fresh_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fresh build drops the tool and instruction, while its record keeps the option fulfilled."""
    switch = tool_call("thread_model", "switch", action="switch", model_name="large", when="after-toolcall")
    original = _reply(
        tmp_path,
        monkeypatch,
        [calls(tool_call("complete_goal", "native"), switch)],
        tools=("thread_model",),
    )
    with_current_room_member_access(original.config)
    original.config.models["large"] = ModelConfig(provider="openai", id="large-model")
    next_model = ScriptedModel([answer("Final on the new model.")])
    install_model_providers(monkeypatch, {"large": next_model})
    await _stream(original, owner_run=_OWNER)

    [first] = original.model.requests
    [second] = next_model.requests
    assert "complete_goal" in {tool.name for tool in first.tools}
    assert "complete_goal" not in {tool.name for tool in second.tools}
    assert GOAL_INSTRUCTIONS in goal_context(first.messages)
    assert GOAL_INSTRUCTIONS not in goal_context(second.messages)
    records = original.storage.list_runs(SESSION_ID)
    assert len(records) == 2
    assert [restore_owner_run(record) for record in records] == [
        replace(_OWNER, fulfilled=True, goal_action="complete"),
    ] * 2


@pytest.mark.asyncio
async def test_resume_preserves_unseen_context_before_goal_instructions() -> None:
    """An approval must reproduce the original request prefix up to its tool call."""
    turn = TurnMessages(
        context=(Message(role="user", content="Unseen thread message"),),
        prompt=Message(role="user", content="Request approval"),
        transient=(
            *resolve_owner_run(_OWNER).context_messages(),
            Message(role="user", content="Memory", is_turn_context=True),
        ),
    )
    prefix = [Message(role="system", content="system"), *turn.in_request_order()]
    paused = RunRecord(
        run_id="paused",
        status=RunStatus.paused,
        metadata=owner_run_metadata({}, _OWNER),
        messages=[m for m in prefix if not m.ephemeral],
    )
    paused.messages.append(Message(role="assistant", tool_calls=[tool_call("calculate", "pending")]))
    await resume_owner_run(paused)
    assert [m.content for m in paused.messages[:-1]] == [m.content for m in prefix]
