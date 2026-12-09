"""Same-turn continuation of a team reply after a member switches the thread's model.

A member's ``switch_thread_model`` call (the real ``thread_model`` tool) for the current response ends its run; the turn
then runs again with a continuation prompt, rebuilding the leader and members on the new model. A switch from the next
turn is answered in the member's run. Providers are scripted at the team runtime seam (``tests/team_turn_helpers.py``).
"""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from mindroom.agent_loop.build import tool_owners_by_agent
from mindroom.agents import create_agent
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.hooks.types import EnrichmentItem
from mindroom.llm.provider import TextDelta
from mindroom.llm.request_context import current_llm_request_log_context
from mindroom.llm.runs import RunRecord, TeamRunRecord
from mindroom.teams.members import resolve_exact_team_members
from mindroom.tool_system.authoring import Toolkit
from mindroom.turn_continuation import TURN_CONTINUATION_LIMIT
from tests.daytona_helpers import FakeDaytona
from tests.fakes.scripted_model import Await, ScriptStep, answer, calls, tool_call
from tests.room_settings_helpers import set_room_model_override
from tests.scripted_agent_helpers import registered_toolkit
from tests.team_turn_helpers import (
    PROBE_TOOL,
    ROOM_ID,
    SESSION_ID,
    ProbeToolkit,
    TeamTurn,
    authored_team_config,
    build_team_turn,
    delegate,
    registered_probe,
)
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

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
    extra_tools: Sequence[str] = (),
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
                "tools": ["thread_model", PROBE_TOOL, *extra_tools],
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
    assert CONTINUATION_MARK in contents[-1]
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
async def test_an_after_call_switch_rebuilds_the_leader_and_members_on_the_new_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe: type[ProbeToolkit],
) -> None:
    """Keeping the first attempt's members would make a switch for the current reply wait until the next turn."""
    team = _team(
        tmp_path,
        monkeypatch,
        default=[delegate("call-team", "general", "Switch"), answer("Switching.")],
        general=[calls(tool_call("model", "call-model")), calls(_switch("after-toolcall"))],
        large=[
            delegate("call-again", "general", "Finish"),
            calls(tool_call("model", "call-model-2")),
            answer("Member finished."),
            answer("Finished with the new model."),
        ],
    )

    text = await team.respond(message=PROMPT)

    assert text.endswith("Finished with the new model.")
    # A member's tools run under the member's own model: its configured one first, the switched one after the rebuild.
    assert probe.active_models == ["general-model", "large"]
    assert len(team.models["large"].requests) == 4


@pytest.mark.asyncio
async def test_a_member_keeps_its_daytona_sandbox_and_directory_after_a_model_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh delegation after a same-reply switch reuses the member's sandbox and working directory."""
    sdk = FakeDaytona(monkeypatch)
    team = _team(
        tmp_path,
        monkeypatch,
        extra_tools=("daytona",),
        default=[delegate("call-team", "general", "Open the project and switch models"), answer("Switching.")],
        general=[
            calls(tool_call("daytona_files", "cd", action="change_directory", path="project")),
            calls(_switch("after-toolcall")),
        ],
        large=[
            delegate("call-again", "general", "Write in the project directory"),
            calls(tool_call("daytona_files", "write", action="create_file", path="state.txt", content="written")),
            answer("Written."),
            answer("Finished with the new model."),
        ],
    )
    get_runtime_credentials_manager(team.runtime_paths).save_credentials("daytona", {"api_key": "daytona-test-key"})

    text = await team.respond(message=PROMPT)

    assert text.endswith("Finished with the new model.")
    [sandbox_id] = sdk.created
    assert sdk.lookups == [sandbox_id]
    assert sdk.sandboxes[sandbox_id].files == {"/home/daytona/project/state.txt": "written"}


class _ProjectTools(Toolkit):
    requires_connect = True

    def __init__(self) -> None:
        super().__init__(name="project", tools=[self.project_directory])
        self.cwd = "/workspace"
        self.refused = False

    def project_directory(self, path: str | None = None, *, refuse: bool = False) -> str:
        """Change or report the working directory unless a restore was refused."""
        if path is not None:
            self.cwd = path
        self.refused |= refuse
        return "project refused" if self.refused else self.cwd

    def snapshot_run_state(self) -> dict[str, str]:
        return {"cwd": self.cwd}

    def restore_run_state(self, state: Mapping[str, Any] | None) -> None:
        self.refused = state is None
        if state is not None:
            self.cwd = state["cwd"]

    def run_state_refused(self) -> bool:
        return self.refused

    def close(self) -> None:
        self.cwd = "closed"
        self.refused = False


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", [False, True], ids=["cwd", "refusal"])
async def test_a_member_carries_pre_close_state_across_delegations_and_a_model_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    refused: bool,
) -> None:
    with registered_toolkit("project", _ProjectTools):
        team = _team(
            tmp_path,
            monkeypatch,
            extra_tools=("project",),
            default=[
                delegate("open", "general", "Open project"),
                delegate("check", "general", "Check and switch"),
                answer("Switching."),
            ],
            general=[
                calls(tool_call("project_directory", "cd", path="/workspace/project", refuse=refused)),
                answer("Opened"),
                calls(tool_call("project_directory", "before-switch")),
                calls(_switch("after-toolcall")),
            ],
            large=[
                delegate("check-again", "general", "Check project"),
                calls(tool_call("project_directory", "after-switch")),
                answer("Checked"),
                answer("Finished with the new model."),
            ],
        )
        text = await team.respond(message=PROMPT)

    assert text.endswith("Finished with the new model.")
    session = team.storage.load_session(SESSION_ID)
    assert session is not None
    results = {
        tool.tool_call_id: tool.result
        for run in session.runs
        if isinstance(run, RunRecord)
        for tool in run.tools or ()
        if tool.tool_name == "project_directory"
    }
    expected = "project refused" if refused else "/workspace/project"
    assert results == dict.fromkeys(("cd", "before-switch", "after-switch"), expected)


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
        default=[delegate("call-team", "general", "Switch"), answer("Switching.")],
        general=[calls(_switch("after-toolcall"))],
        large=[[TextDelta("Half"), Await(wait_to_be_stopped)]],
    )
    task = asyncio.create_task(team.stream(message=PROMPT))
    await asyncio.wait_for(streaming.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    snapshot = team.recorder.interrupted_snapshot()
    assert "Switching." not in snapshot.partial_text
    assert snapshot.partial_text.endswith("Half")
    assert [tool.tool_name for tool in snapshot.completed_tools] == ["thread_model", "delegate_task_to_member"]


@pytest.mark.asyncio
async def test_each_attempt_logs_the_prompt_it_sent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The request log of a continuation attempt names the continuation prompt, not the original message."""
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

    assert logged[0] == PROMPT
    assert CONTINUATION_MARK in str(logged[1])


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
