"""Same-turn continuation of a team reply after a member switches the thread's model.

A member's ``switch_thread_model`` call (the real ``thread_model`` tool) for the current response ends its run; the turn
then runs again with a continuation prompt, rebuilding the leader and members on the new model. A switch from the next
turn, or in a reply resumed after an approval, is answered in the member's run. Providers are scripted at the team runtime seam (``tests/team_turn_helpers.py``).
"""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from structlog.testing import capture_logs

from mindroom.agent_loop.build import tool_owners_by_agent
from mindroom.agents import create_agent
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.projection import ProjectedEvent
from mindroom.final_delivery import Failed, FailureCause
from mindroom.hooks.types import EnrichmentItem
from mindroom.llm.errors import InvalidRequest
from mindroom.llm.provider import TextDelta
from mindroom.llm.request_context import bind_logging_config, current_llm_request_log_context
from mindroom.llm.runs import RunRecord, TeamRunRecord
from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
from mindroom.response_turn import CompletedApprovalRun, PausedAnswer, ResponsePausedForApproval
from mindroom.teams.members import resolve_exact_team_members
from mindroom.thread_models import resolve_thread_model_override
from mindroom.turn_continuation import TURN_CONTINUATION_LIMIT
from tests.approval_continuation_helpers import (
    admit_approval_source,
    approval_continuation,
    decided_calls,
    resumed_approval,
)
from tests.fakes.scripted_model import Await, ScriptStep, answer, calls, tool_call
from tests.reply_span_helpers import paused_for_approval
from tests.response_runner_helpers import _bot, _noop_typing, _plain_request
from tests.room_settings_helpers import set_room_model_override
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.team_turn_helpers import (
    PROBE_TOOL,
    ROOM_ID,
    SESSION_ID,
    THREAD_ID,
    ProbeToolkit,
    TeamTurn,
    authored_team_config,
    build_team_turn,
    delegate,
    member_approval,
    registered_probe,
)
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from mindroom.final_delivery import TurnEnding

PROMPT = "Switch to the large model and finish the task."
CONTINUATION_MARK = "MODEL SWITCH TOOL CALL COMPLETED"


@pytest.fixture(autouse=True)
def probe() -> Iterator[type[ProbeToolkit]]:
    """Register the probe toolkit the member's config names."""
    with registered_probe() as toolkit:
        yield toolkit


def _team(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    default: Sequence[Sequence[ScriptStep]] = (),
    general: Sequence[Sequence[ScriptStep]] = (),
    large: Sequence[Sequence[ScriptStep]] = (),
) -> TeamTurn:
    """Build the ad hoc team of ``general``, which may switch the thread's model to ``large``.

    The leader runs on ``default`` and the member on ``general-model`` until a switch moves them to ``large``.
    """
    authored = authored_team_config(
        {
            "general": {
                "display_name": "GeneralAgent",
                "role": "Answers.",
                "model": "general-model",
                "tools": ["thread_model", PROBE_TOOL],
            },
        },
        models=("default", "general-model", "large"),
    )
    return build_team_turn(
        tmp_path,
        monkeypatch,
        authored,
        members=("general",),
        scripts={"default": default, "general-model": general, "large": large},
    )


def _switch(when: str, *, model_name: str = "large", call_id: str = "call-switch") -> dict[str, Any]:
    return tool_call("thread_model", call_id, action="switch", model_name=model_name, when=when)


def _completed_tool_names(team: TeamTurn) -> list[str | None]:
    return [entry.tool_name for entry in team.recorder.completed_tools]


@pytest.mark.asyncio
@pytest.mark.parametrize("show_tool_calls", [True, False])
async def test_a_member_s_next_turn_switch_is_answered_in_the_member_s_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    show_tool_calls: bool,
) -> None:
    """The member reads its switch's result and answers, so the leader answers once and the turn runs one attempt.

    The leader sends two requests instead of three, and no request carries a continuation prompt.
    """
    team = _team(
        tmp_path,
        monkeypatch,
        default=[delegate("call-team", "general", "Switch"), answer("Finished the task.")],
        general=[calls(_switch("next-turn")), answer("The large model answers from the next message.")],
    )
    with patch("mindroom.teams.members.create_agent", wraps=create_agent) as build:
        text = await team.respond(message=PROMPT, show_tool_calls=show_tool_calls)
    session = team.storage.load_session(SESSION_ID)
    assert session is not None
    run_ids = [run.run_id for run in session.runs if isinstance(run, TeamRunRecord)]

    assert text.endswith("Finished the task.")
    assert build.call_count == 1
    leader = team.models["default"]
    assert len(leader.requests) == 2
    assert all(
        CONTINUATION_MARK not in str(message.content) for request in leader.requests for message in request.messages
    )
    assert team.models["large"].requests == []
    assert run_ids == ["run-1"]
    assert team.recorder.run_id == "run-1"
    assert team.recorder.outcome == "completed"
    assert team.recorder.assistant_text.endswith("Finished the task.")
    assert "thread_model" in _completed_tool_names(team)


@pytest.mark.asyncio
async def test_a_continuation_on_the_session_s_first_turn_replays_the_first_attempt_from_its_new_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first attempt gives the scope its first session; the continuation stores into it and replays that attempt."""
    team = _team(
        tmp_path,
        monkeypatch,
        default=[delegate("call-team", "general", "Switch"), answer("Switching.")],
        general=[calls(_switch("after-toolcall"))],
        large=[answer("Finished the task.")],
    )
    assert team.storage.load_session(SESSION_ID) is None
    await team.respond(message=PROMPT)

    first = team.models["default"].requests[0]
    [continued] = team.models["large"].requests
    contents = [str(message.content) for message in continued.messages]
    [first_prompt] = [str(message.content) for message in first.messages if message.role == "user"]
    assert first_prompt in contents[:-1]
    assert "Switching." in contents
    current, notice = continued.messages[-2:]
    assert current.get_content_string() == first_prompt
    assert notice.meta.runtime_event == "attempt"
    assert CONTINUATION_MARK in notice.get_content_string()
    session = team.storage.load_session(SESSION_ID)
    assert session is not None
    run_ids = [run.run_id for run in session.runs if isinstance(run, TeamRunRecord)]
    assert len(run_ids) == 2
    assert team.recorder.run_id == run_ids[-1]


@pytest.mark.asyncio
async def test_model_changes_made_mid_turn_do_not_reach_the_rebuilt_members(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The member models a turn starts with are pinned for an attempt that applies no model, an empty run's retry."""

    async def change_the_room_default() -> None:
        set_room_model_override(team.runtime_paths, room_id=ROOM_ID, model_name="general-model")

    team = _team(
        tmp_path,
        monkeypatch,
        # The room default reaches the member, not the ad hoc team's leader, which runs on ``default``.
        default=[
            [Await(change_the_room_default), *answer("")],
            delegate("call-team", "general", "Finish"),
            answer("Finished the task."),
        ],
        large=[answer("Done.")],
    )
    set_room_model_override(team.runtime_paths, room_id=ROOM_ID, model_name="large")

    text = await team.respond(message=PROMPT)

    assert text.endswith("Finished the task.")
    assert len(team.models["large"].requests) == 1
    assert team.models["general-model"].requests == []


@pytest.mark.asyncio
async def test_a_config_reload_mid_turn_does_not_reach_the_rebuilt_members(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn runs on the config it started with: the members its continuation rebuilds keep that config's roles."""

    async def reload_the_config() -> None:
        reloaded = team.config.model_copy(deep=True)
        reloaded.agents["general"].role = "Reloaded role."
        team.orchestrator.config = reloaded

    team = _team(
        tmp_path,
        monkeypatch,
        default=[delegate("call-team", "general", "Switch"), answer("Switching.")],
        general=[[Await(reload_the_config), *calls(_switch("after-toolcall"))]],
        # The rebuilt leader and member both run on ``large``: the leader delegates, the member answers, the leader ends.
        large=[delegate("call-again", "general", "Finish"), answer("Done."), answer("Finished the task.")],
    )

    text = await team.respond(message=PROMPT)

    assert text.endswith("Finished the task.")
    [first] = (str(request.messages[0].content) for request in team.models["general-model"].requests)
    rebuilt = str(team.models["large"].requests[1].messages[0].content)
    assert "Answers." in first
    assert "Answers." in rebuilt
    assert "Reloaded role." not in rebuilt


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["before-stream", "added-member", "tightened-member"])
async def test_team_budget_fallback_uses_live_caps_of_running_members(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """An added member doesn't cap the running turn, but a retained member's live restriction does."""
    authored = authored_team_config(
        {
            "a": {
                "display_name": "A",
                "allow_ai_tags": ["shared", "local"],
                "model": "member",
                "tools": ["thread_model"],
            },
            "b": {"display_name": "B", "allow_ai_tags": ["shared", "local"]},
            "c": {"display_name": "C", "allow_ai_tags": ["shared"]},
        },
        teams={"pair": {"display_name": "Pair", "role": "Work together", "agents": ["a", "b"]}},
        models=("default", "member", "shared", "local"),
    )
    for name, model in authored["models"].items():
        model["id"] = f"test-{name}"
        model["tags"] = ["local" if name == "local" else "shared"]
    authored["models"]["shared"]["pricing"] = {"input": 1, "output": 1}
    authored["budgets"] = {"fallback_model": "local", "monthly_limit_usd": 0}

    async def reload_the_config() -> None:
        live = team.config.model_copy(deep=True)
        if change == "tightened-member":
            live.agents["b"].allow_ai_tags = ["shared"]
        else:
            live.teams["pair"].agents.append("c")
        team.orchestrator.config = live

    switch = calls(_switch("after-toolcall", model_name="shared"))
    if change != "before-stream":
        switch.insert(0, Await(reload_the_config))
    team = build_team_turn(
        tmp_path,
        monkeypatch,
        authored,
        members=("a", "b"),
        team_name="pair",
        scripts={
            "default": [delegate("delegate-a", "a", "Switch"), answer("Initial attempt finished.")],
            "member": [switch, answer("Refused.")],
            "local": [answer("Continued on local.")],
        },
    )
    team.runtime = replace(team.runtime, config_provider=lambda: team.orchestrator.config)
    if change == "before-stream":
        await reload_the_config()

    text = await team.respond(message="Switch to shared and continue.")
    active = resolve_thread_model_override(team.runtime_paths, THREAD_ID, config=team.orchestrator.config).active
    if change == "tightened-member":
        followup = team.models["member"].requests[-1]
        [rejection] = [item for item in followup.messages if item.tool_call_id == "call-switch"]
        assert json.loads(rejection.get_content_string())["message"] == (
            "The budget-adjusted model is not allowed for this response."
        )
        assert not active
        assert not team.models["local"].requests
    else:
        assert text.endswith("Continued on local.")
        assert "**Team Response** (A, B)" in text
        assert active["pair"] == "shared"


@pytest.mark.asyncio
async def test_an_after_call_switch_rebuilds_the_leader_and_members_on_the_new_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe: type[ProbeToolkit],
) -> None:
    """Keeping the first attempt's members would make a switch for the current reply wait until the next turn."""
    team = _team(
        tmp_path,
        monkeypatch,
        default=[delegate("call-team", "general", "Switch"), answer("Discarded violet switch draft.")],
        general=[calls(tool_call("model", "call-model")), calls(_switch("after-toolcall"))],
        large=[
            delegate("call-again", "general", "Finish"),
            calls(tool_call("model", "call-model-2")),
            answer("Member finished."),
            answer("Finished with the new model."),
        ],
    )

    team.config.debug.log_llm_requests = True
    with bind_logging_config(lambda: team.config), capture_logs() as logs:
        text = await team.respond(message=PROMPT)

    assert text.endswith("Finished with the new model.")
    [completed] = [log for log in logs if log["event"] == "team_response_completed"]
    assert completed["response_text"].endswith("Finished with the new model.")
    assert "Discarded violet switch draft." not in completed["response_text"]
    # A member's tools run under the member's own model: its configured one first, the switched one after the rebuild.
    assert probe.active_models == ["general-model", "large"]
    assert len(team.models["large"].requests) == 4


def _assert_team_resume_error(failed: TurnEnding, logs: list[dict[str, Any]], *, message: str) -> None:
    assert isinstance(failed, Failed)
    assert failed.cause is FailureCause.ERROR
    assert failed.detail is not None
    assert message.splitlines()[0] in failed.detail
    assert failed.error_info is not None
    assert failed.error_info["status_code"] == 400
    assert message.splitlines()[0] not in repr(logs)
    shape = {"chars": len(message), "lines": 2, "triple_backticks": 0, "ascii": False}
    events = {event["event"]: event for event in logs}
    generation = events["Error during response generation"]
    assert generation["error_shape"] == shape
    assert generation["error_frames"]
    assert "exc_info" not in generation
    assert events["Error in response delivery"]["failure_reason_shape"] == shape
    assert events["agent_error"]["error_shape"] == shape
    assert events["agent_error"]["provider"] == "Synthetic"


@pytest.mark.asyncio
@pytest.mark.parametrize("leader_fails", [False, True], ids=["finishes", "provider-error"])
async def test_a_switch_after_an_approval_applies_from_the_next_message_and_says_so(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe: type[ProbeToolkit],
    *,
    leader_fails: bool,
) -> None:
    """A resumed team reply cannot continue on another model, so the switch must neither stop it nor promise that."""
    message = "Invented provider echo \n秘密"

    async def fail_leader() -> None:
        raise InvalidRequest(message, provider="Synthetic", status_code=400)

    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    team = _team(
        tmp_path,
        monkeypatch,
        default=[
            delegate("call-team", "general", "Touch it"),
            [Await(fail_leader)] if leader_fails else answer("Finished the task."),
        ],
        general=[
            calls(tool_call("touch", "call-touch", label="approved")),
            calls(_switch("after-toolcall")),
            answer("Member finished."),
        ],
    )
    team.config.background_tool_jobs.enabled = False
    team.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="touch", action="require_approval")],
    )
    sender, event_id, body = "@user:localhost", "$old", "Read this before the approval."
    context = ResolvedVisibleMessage.synthetic(sender=sender, event_id=event_id, body=body)
    with pytest.raises(ResponsePausedForApproval) as raised:
        await team.stream(message=PROMPT, thread_history=[context])
    paused = raised.value.paused
    assert probe.calls == []

    runner.deps.runtime.orchestrator.config = team.config
    store = runner.deps.replies.store
    await admit_approval_source(store)
    await store.admit(
        InboundEvent(
            event_id="$delete",
            room_id=ROOM_ID,
            thread_id=THREAD_ID,
            sender=sender,
            origin_server_ts=2,
            kind=EventKind.REDACTION,
            event_class=EventClass.CONTEXT_ONLY,
            source={"redacts": event_id},
        ),
        ProjectedEvent(
            event_id="$delete",
            room_id=ROOM_ID,
            thread_id=THREAD_ID,
            sender=sender,
            origin_server_ts=2,
            content={},
            redacts_event_id=event_id,
        ),
    )
    continuation = approval_continuation(
        run_id=paused.run_id,
        session_id=SESSION_ID,
        entity_kind="team",
        room_id=ROOM_ID,
        requester_id=team.runtime.requester_id,
        execution_identity=team.identity,
        runtime_model_name=paused.runtime_model_name,
        history_scope=team.scope,
        team_member_names=team.member_names,
        team_member_model_names=paused.team_member_model_names,
        team_mode="coordinate",
        calls=decided_calls([member_approval("call-touch", "approved", agent="general")], {"call-touch": True}),
    )
    assert await paused_for_approval(store, continuation) is not None
    paused_answer = PausedAnswer(paused.response_text, paused.tool_trace, paused.response_presentation_state)
    with (
        patch.object(runner.deps.tool_runtime, "build_turn_context", return_value=team.runtime),
        patch("mindroom.approval.continuation_runner._paused_answer", return_value=paused_answer),
        patch("mindroom.reply_turn.request.typing_indicator", _noop_typing),
    ):
        async with resumed_approval(bot, continuation) as claimed:
            if leader_fails:
                with capture_logs() as logs:
                    failed = await runner.approvals._run_claimed_approval_lifecycle(claimed, target=team.runtime.target)
                _assert_team_resume_error(failed, logs, message=message)
                assert probe.calls == ["approved"]
                return
            result = await runner.approvals._continue_entity_call(
                claimed,
                request=_plain_request(team.runtime.target, source_event_id="$source"),
                target=team.runtime.target,
                progress=None,
            )

    assert isinstance(result, CompletedApprovalRun)
    assert result.response_text.endswith("Finished the task.")
    assert "Member finished." in result.response_text
    assert probe.calls == ["approved"]
    assert team.models["large"].requests == []
    before, after = [
        "\n".join(message.get_content_string() for message in request.messages)
        for request in team.models["default"].requests
    ]
    assert body in before
    assert body not in after
    assert "[message deleted]" in after
    [switched] = [
        message
        for message in team.models["general-model"].requests[-1].messages
        if message.tool_call_id == "call-switch"
    ]
    payload = json.loads(str(switched.content))
    assert (payload["status"], payload["model"], payload["when"]) == ("ok", "large", "next-turn")
    assert payload["note"] == (
        "This reply can't change models now. The new model applies from the next message in this thread."
    )
    override = resolve_thread_model_override(team.runtime_paths, THREAD_ID, config=team.config)
    assert override.active["general"] == "large"


@pytest.mark.asyncio
async def test_a_members_switch_continues_the_team_with_the_turn_context_sent_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe: type[ProbeToolkit],  # noqa: ARG001
) -> None:
    """The leader's run, whose member run a switch stopped, stores no turn context; the continuation sends it once."""
    team = _team(
        tmp_path,
        monkeypatch,
        default=[delegate("call-team", "general", "Switch"), answer("Switching.")],
        general=[calls(_switch("after-toolcall"))],
        large=[answer("Finished with the new model.")],
    )
    location = EnrichmentItem(key="location", text="Alice is in Lisbon.", persist=False)

    text = await team.respond(message=PROMPT, ctx=team.ctx(transient_enrichment_items=(location,)))

    assert text.endswith("Finished with the new model.")
    [continued] = team.models["large"].requests
    assert sum(str(message.content).count("Alice is in Lisbon.") for message in continued.messages) == 1


@pytest.mark.asyncio
async def test_a_later_rebuild_keeps_the_model_an_after_call_switch_gave_the_members(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe: type[ProbeToolkit],
) -> None:
    """A rebuild after a switch's rebuild keeps the switched model; the members never fall back to their configured one."""
    team = _team(
        tmp_path,
        monkeypatch,
        default=[delegate("call-team", "general", "Switch"), answer("Switching.")],
        general=[calls(tool_call("model", "call-model")), calls(_switch("after-toolcall"))],
        large=[
            # The leader's empty answer runs the turn once more, a retry that applies no model of its own.
            answer(""),
            delegate("call-again", "general", "Finish"),
            calls(tool_call("model", "call-model-2")),
            answer("Member finished."),
            answer("Finished with the new model."),
        ],
    )

    text = await team.respond(message=PROMPT)

    assert text.endswith("Finished with the new model.")
    assert probe.active_models == ["general-model", "large"]


@pytest.mark.asyncio
async def test_the_last_successful_switch_wins_over_a_later_rejected_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejected sibling call cannot hide a successful switch in the same member batch."""
    team = _team(
        tmp_path,
        monkeypatch,
        default=[delegate("call-team", "general", "Switch"), answer("Switching.")],
        general=[
            calls(
                _switch("after-toolcall", call_id="call-switch"),
                _switch("after-toolcall", model_name="missing", call_id="call-rejected"),
            ),
        ],
        large=[answer("Finished with the successful model.")],
    )

    text = await team.respond(message=PROMPT)

    assert text.endswith("Finished with the successful model.")
    session = team.storage.load_session(SESSION_ID)
    assert session is not None
    [member] = [run for run in session.runs if isinstance(run, RunRecord)]
    assert member.tools is not None
    assert [json.loads(str(tool.result))["status"] for tool in member.tools] == ["ok", "error"]


@pytest.mark.asyncio
async def test_repeated_switches_without_an_answer_end_with_the_limit_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = TURN_CONTINUATION_LIMIT + 1
    switching = (delegate("call-team", "general", "Switch"), answer(""))
    team = _team(
        tmp_path,
        monkeypatch,
        default=list(switching),
        general=[calls(_switch("after-toolcall"))],
        # After the first switch, the leader and its member both run on ``large`` and switch again.
        large=[
            step for _ in range(attempts - 1) for step in (switching[0], calls(_switch("after-toolcall")), switching[1])
        ],
    )

    text = await team.respond(message="Keep switching models.")

    assert len(team.models["default"].requests) == 2
    assert len(team.models["large"].requests) == 3 * (attempts - 1)
    assert "did not produce a final answer" in text
    assert team.recorder.outcome == "completed"
    assert "did not produce a final answer" in team.recorder.assistant_text


@pytest.mark.asyncio
async def test_a_stop_during_the_continuation_records_only_its_text_and_the_first_attempt_s_calls_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The spent attempt's text is gone from the interrupted turn; its finished calls are kept, once."""
    streaming = asyncio.Event()

    async def wait_to_be_stopped() -> None:
        streaming.set()
        await asyncio.Event().wait()

    team = _team(
        tmp_path,
        monkeypatch,
        default=[delegate("call-team", "general", "Switch"), answer("Discarded violet switch draft.")],
        general=[calls(_switch("after-toolcall"))],
        large=[[TextDelta("Half"), Await(wait_to_be_stopped)]],
    )
    team.config.debug.log_llm_requests = True
    with bind_logging_config(lambda: team.config), capture_logs() as logs:
        task = asyncio.create_task(team.stream(message=PROMPT))
        await asyncio.wait_for(streaming.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not any(log["event"] == "team_response_completed" for log in logs)

    snapshot = team.recorder.interrupted_snapshot()
    assert "Discarded violet switch draft." not in snapshot.partial_text
    assert snapshot.partial_text.endswith("Half")
    assert [tool.tool_name for tool in snapshot.completed_tools] == ["thread_model", "delegate_task_to_member"]


@pytest.mark.asyncio
async def test_each_attempt_logs_the_prompt_it_sent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The request log names the same user request in both attempts, separately from the switch notice."""
    logged: list[object] = []

    async def log_prompt() -> None:
        logged.append(current_llm_request_log_context().get("current_turn_prompt"))

    team = _team(
        tmp_path,
        monkeypatch,
        default=[[Await(log_prompt), *delegate("call-team", "general", "Switch")], answer("Switching.")],
        general=[calls(_switch("after-toolcall"))],
        large=[[Await(log_prompt), *answer("Finished the task.")]],
    )

    await team.respond(message=PROMPT)

    assert logged == [PROMPT, PROMPT]


@pytest.mark.asyncio
async def test_members_built_without_a_resumable_driver_leave_out_their_approval_gated_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller that cannot pause and resume a run, the default, builds members without the calls approval gates."""
    team = _team(tmp_path, monkeypatch)
    team.config.tool_approval = ToolApprovalConfig(rules=[ApprovalRuleConfig(match="touch", action="require_approval")])

    async def tool_names(**kwargs: Any) -> set[str]:  # noqa: ANN401
        members = await resolve_exact_team_members(
            ["general"],
            config=team.config,
            runtime_paths=team.runtime_paths,
            execution_identity=team.identity,
            refresh_scheduler=None,
            active_model_names={"general": turn_model(team.config, team.runtime_paths, "general").model_name},
            **kwargs,
        )
        return {name for _agent, name in tool_owners_by_agent(members.build("general", members.model_names["general"]))}

    assert "touch" not in await tool_names()
    assert {"touch", "scope"} <= await tool_names(supports_native_tool_approval=True)
    assert "scope" in await tool_names()
