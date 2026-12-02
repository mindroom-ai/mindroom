"""Owner tools reserve their names locally; completion is a durable native receipt."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom import owner_run_options
from mindroom.agent_cli.cli_shell_window import cli_callable
from mindroom.agent_cli.minimal_agent import presented_build
from mindroom.agent_loop.model_loop import LoopHooks
from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.spec import AgentSpec, RunContext, UnstoredSession
from mindroom.config.models import ModelConfig
from mindroom.constants import MATRIX_EVENT_ID_METADATA_KEY, OWNER_RUN_METADATA_KEY
from mindroom.custom_tools.code_mode import code_mode_callable
from mindroom.history.run_checkpoint import recover_interrupted_turn
from mindroom.history.types import HistoryScope
from mindroom.llm.events import RunFinished
from mindroom.llm.messages import Message, is_continuation_notice
from mindroom.llm.provider import ModelRequest
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord, ToolExecution
from mindroom.owner_run_options import (
    OwnerRun,
    OwnerRunOption,
    owner_run_metadata,
    resolve_owner_run,
    restore_owner_run,
)
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.owner_tools import OwnerToolOffer, tool_output_offer
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolGate
from mindroom.tool_system.toolkits import adapt_callable
from tests.access_schema_support import with_current_room_member_access
from tests.conftest import install_model_providers, seed_session
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.test_agent_turn_runtime import SESSION_ID, _reply, _stream
from tests.test_tool_offer_boundaries import _build

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.session_storage.store import ConversationStore


_OWNER = OwnerRun(OwnerRunOption.GOAL, "$rerun")


def _complete() -> str:
    return "finished"


@pytest.fixture
def completion(monkeypatch: pytest.MonkeyPatch) -> OwnerToolOffer:
    """Install a test-only completion binding without enabling any authored option."""
    function = replace(adapt_callable(_complete), name="calculate")
    offer = OwnerToolOffer(AdaptedToolkit("owner", (function,), None), minimal_wire_policy="always")
    monkeypatch.setattr(
        owner_run_options,
        "_GOAL_COMPLETION",
        owner_run_options._Completion(offer, "Finish the work.", "Keep going."),
    )
    return resolve_owner_run(_OWNER).owner_tool_offers[0]


@pytest.mark.asyncio
async def test_owner_offer_reserves_the_name_in_eager_and_deferred_catalogs(
    tmp_path: Path,
    completion: OwnerToolOffer,
) -> None:
    """An owner reserves the name before both native assembly and lazy CLI binding."""
    tools = {"tools": ["shell", "calculator"]}
    standard = _build(tmp_path, tools, owner_tool_offers=(completion,))
    assert standard.spec.functions["calculate"].entrypoint is completion.toolkit.functions[0].entrypoint
    minimal = _build(
        tmp_path,
        {"tools": ["shell", {"calculator": {"defer": True}}]},
        owner_tool_offers=(completion,),
        agent_mode="minimal",
    )
    [deferred] = [entry for entry in minimal.surface.deferred if entry.name == "calculator"]
    assert not (await deferred.materialize()).functions
    assert set(presented_build(minimal).spec.functions) == {"bash", "calculate"}
    for scope in ({"owns_run_tools": False}, {"delegation_depth": 1}):
        child = _build(tmp_path, tools, owner_tool_offers=(completion,), **scope)
        assert child.spec.functions["calculate"].registered_toolkit == "calculator"


def test_native_only_tools_are_excluded_from_both_nested_surfaces(completion: OwnerToolOffer) -> None:
    """Keep scoped lookup nested-callable and retain Monty-specific exclusions."""
    tools = builtin_tool_registry()
    [direct] = completion.project().functions
    [lookup] = tool_output_offer().project().functions
    for function, nested in ((direct, False), (lookup, True), (replace(lookup, gate=ToolGate.POLICY), False)):
        assert cli_callable(function) is nested
        assert code_mode_callable(function, tools=tools) is nested
    # Monty has additional exclusions that the standard CLI does not inherit.
    shell = replace(lookup, registered_toolkit="shell", name="run_shell_command")
    assert cli_callable(shell)
    assert not code_mode_callable(shell, tools=tools)


@pytest.mark.asyncio
async def test_only_a_successful_native_owner_call_discharges_the_obligation(completion: OwnerToolOffer) -> None:
    """A same-named configured call, a failed call, or a member cannot count."""
    [function] = completion.toolkit.functions
    assert function.direct_only
    metadata = owner_run_metadata({"other": 1}, _OWNER)
    prose = Message(role="assistant", content="Already done.")
    plain = ToolExecution(tool_call_id="same-name", tool_name=function.name, is_error=False)
    failed = replace(plain, owner_run_option="goal", is_error=True)
    receipt = replace(plain, owner_run_option="goal")
    member = RunRecord(run_id="member", parent_run_id="leader", metadata=metadata, tools=[receipt])
    record = TeamRunRecord(
        run_id="leader",
        team_id="team",
        metadata=metadata,
        tools=[plain, failed],
        member_responses=[member],
    )
    assert restore_owner_run(member) is None
    assert restore_owner_run(record) == _OWNER
    effects = resolve_owner_run(record=record)
    assert effects.enrichment[0].minimal_required
    assert effects.enrichment[0].cache_policy == "volatile"
    model = ScriptedModel(
        [answer(prose.get_content_string()), calls(tool_call(function.name, "native")), answer("Final.")],
    )
    spec = AgentSpec(id="owner", name="Owner", model=model, system_messages=(), toolkits=(completion.project(),))
    events = [
        event
        async for event in run_agent(
            spec,
            [Message(role="user", content="Do the work.")],
            ctx=RunContext(run_id="native", session=UnstoredSession("test")),
            persist=None,
            request_template=ModelRequest(messages=()),
            hooks=LoopHooks(continue_after_text=effects.continue_after_text),
            metadata=metadata,
        )
    ]
    assert any(is_continuation_notice(item) for item in model.requests[1].messages)
    [native] = [event.record for event in events if isinstance(event, RunFinished)]
    assert native.tools
    assert native.tools[0].owner_run_option == "goal"
    record.tools = native.tools
    restored = restore_owner_run(TeamRunRecord.from_dict(record.to_dict()))
    assert restored == replace(_OWNER, fulfilled=True)
    assert not resolve_owner_run(restored).owner_tool_offers
    assert owner_run_metadata(metadata, None) == {"other": 1}
    assert restore_owner_run(replace(record, metadata={OWNER_RUN_METADATA_KEY: {"option": "plugin"}})) is None


def test_restart_recovers_fulfillment_only_for_the_same_invocation(store: ConversationStore) -> None:
    """Match the persisted invocation even when the rerun only links the old source."""
    scope = HistoryScope(kind="agent", scope_id="code")
    ordinary = replace(_OWNER, invocation="$original")
    # A reaction rerun keeps the original event as its history source, not the synthetic rerun ID.
    rows = [
        RunRecord(
            run_id=owner.invocation,
            agent_id=scope.scope_id,
            session_id="session",
            status=RunStatus.completed,
            metadata=owner_run_metadata({MATRIX_EVENT_ID_METADATA_KEY: "$original"}, owner),
            tools=[
                ToolExecution(tool_call_id="native", tool_name="calculate", is_error=False, owner_run_option="goal"),
            ],
        )
        for owner in (ordinary, _OWNER)
    ]

    seed_session(store, ConversationSession(session_id="session", kind="agent", owner_id=scope.scope_id, runs=rows))
    replay = recover_interrupted_turn(store, "session", scope, {"$rerun"}, natively=False, owner_run=_OWNER)
    assert replay.attempts == ["$rerun"]
    assert replay.owner_run_fulfilled
    edit = recover_interrupted_turn(
        store,
        "session",
        scope,
        {"$original", "$edit"},
        natively=False,
        owner_run=replace(_OWNER, invocation="$edit"),
    )
    assert not edit.owner_run_fulfilled


@pytest.mark.asyncio
async def test_model_switch_carries_fulfillment_to_a_fresh_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    completion: OwnerToolOffer,
) -> None:
    """The fresh build drops the tool and instruction, while its record keeps the option fulfilled."""
    [function] = completion.toolkit.functions
    switch = tool_call("thread_model", "switch", action="switch", model_name="large", when="after-toolcall")
    original = _reply(
        tmp_path,
        monkeypatch,
        [calls(tool_call(function.name, "native"), switch)],
        tools=("thread_model",),
    )
    with_current_room_member_access(original.config)
    original.config.models["large"] = ModelConfig(provider="openai", id="large-model")
    next_model = ScriptedModel([answer("Final on the new model.")])
    install_model_providers(monkeypatch, {"large": next_model})
    await _stream(original, owner_run=_OWNER)

    [first] = original.model.requests
    [second] = next_model.requests
    assert function.name in {tool.name for tool in first.tools}
    assert function.name not in {tool.name for tool in second.tools}
    assert any(
        "Finish the work." in message.get_content_string() for message in first.messages if message.role == "system"
    )
    assert not any(
        "Finish the work." in message.get_content_string() for message in second.messages if message.role == "system"
    )
    records = original.storage.list_runs(SESSION_ID)
    assert len(records) == 2
    assert [restore_owner_run(record) for record in records] == [replace(_OWNER, fulfilled=True)] * 2
