"""Daytona checkpoints on team member runs across a stored approval resume."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.agent_loop.model_loop import EMPTY_REQUEST, NO_HOOKS
from mindroom.agent_loop.spec import AgentSpec, RunContext
from mindroom.history.request_messages import build_resume_request
from mindroom.history.storage import new_scope_session
from mindroom.history.types import HistoryScope
from mindroom.llm.errors import ProviderError
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord
from mindroom.session_storage.agent_storage import create_state_storage
from mindroom.session_storage.schema import TableNames
from mindroom.session_storage.store import persist_to
from mindroom.teams.resume import hydrate_team_member_runs
from mindroom.teams.spec import MemberBuild, TeamMember
from mindroom.tool_system.tool_function import ToolGate
from mindroom.tool_system.toolkit_run_state import (
    adelete_toolkit_run_state,
    aload_toolkit_run_state,
    run_state_checkpoint,
)
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tools.daytona import _DaytonaTools
from tests.daytona_helpers import FakeDaytona
from tests.fakes.scripted_model import Await, answer, calls, tool_call
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.teams.squad import (
    REQUESTER,
    SQUAD,
    approval,
    calculator,
    collect,
    member,
    prompt,
    resume_team,
    scripted,
    start_team,
    team_spec,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.agent_loop.model_loop import LoopState
    from mindroom.agent_loop.tools import ToolBatch
    from mindroom.event_journal.approval_calls import ApprovalCall
    from mindroom.tool_system.tool_function import ToolkitClose
    from tests.fakes.scripted_model import ScriptedModel


def _checker(model: ScriptedModel, *, sandbox_id: str | None = None, gated_action: str | None = None) -> TeamMember:
    async def plan_batch(_state: LoopState, batch: ToolBatch) -> ToolBatch:
        for call in batch.planned:
            execution = call.execution
            if execution.tool_name == "daytona_files" and (execution.tool_args or {}).get("action") == gated_action:
                gated = replace(call.function, gate=ToolGate.POLICY)
                call.execution = gated.planned_execution(execution.tool_call_id, execution.tool_args)
        return batch

    def build() -> MemberBuild:
        daytona = _DaytonaTools(api_key="test-key", persistent=True, sandbox_id=sandbox_id)
        fresh_state = daytona.snapshot_run_state()

        async def connect() -> ToolkitClose:
            async def close() -> None:
                # Simulate a connected plugin that clears its cwd and refusal during cleanup.
                daytona.restore_run_state(fresh_state)

            return close

        adapted = replace(
            adapt_toolkit(daytona, key="daytona"),
            connect=connect,
            run_state=run_state_checkpoint(daytona, registered_name="daytona"),
        )
        return MemberBuild(
            spec=AgentSpec(id="checker", name="Checker", model=model, system_messages=(), toolkits=(adapted,)),
            new_hooks=lambda: replace(NO_HOOKS, plan_tool_batch=plan_batch) if gated_action is not None else NO_HOOKS,
            request_template=EMPTY_REQUEST,
            toolkit_owners={("checker", fn.name): "daytona" for fn in adapted.functions},
        )

    return TeamMember(id="checker", name="Checker", role="Check files", build=build)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("missing", "pinned"),
    [(None, True), ("member", True), ("legacy", True), ("legacy", False)],
    ids=["checkpoint", "missing-member", "legacy", "legacy-unpinned"],
)
async def test_team_member_daytona_resume(  # noqa: PLR0915 - two approvals in the same reply
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing: str | None,
    *,
    pinned: bool,
) -> None:
    """Later delegations preserve the resumed member's sandbox or refusal, even across another pause."""
    sdk = FakeDaytona(monkeypatch)
    sandbox_id = "checker-sandbox" if pinned else "auto1"
    if pinned:
        sdk.add_sandbox(sandbox_id)
    root, project = "/home/daytona/state.txt", "/home/daytona/project/state.txt"
    write = {"action": "create_file", "path": "state.txt", "content": "updated"}
    math = {"a": 2, "b": 3}

    def delegate_read(call_id: str) -> list:
        return calls(tool_call("delegate_task_to_member", call_id, member_id="checker", task="Read the file."))

    def read(call_id: str) -> list:
        return calls(tool_call("daytona_inspect", call_id, action="read_file", path="state.txt"))

    leader = scripted(
        "leader",
        calls(tool_call("delegate_task_to_member", "delegate-write", member_id="checker", task="Write the file.")),
        delegate_read("delegate-read"),
        *([calls(tool_call("multiply", "math", **math)), delegate_read("again")] if missing else []),
        answer("Done."),
    )
    checker = scripted(
        "checker",
        calls(tool_call("daytona_run", "cd", action="shell", command="cd project")),
        calls(tool_call("daytona_files", "write", **write)),
        answer("Resumed."),
        read("read"),
        answer("Read."),
        *([read("read-again"), answer("Read again.")] if missing else []),
    )

    checker_member = _checker(checker, sandbox_id=sandbox_id if pinned else None, gated_action="create_file")
    team = team_spec(
        "squad",
        "Squad",
        leader,
        "You lead.",
        (checker_member,),
        toolkits=(calculator(gate_multiply=True),),
    )
    scope = HistoryScope(kind="team", scope_id="squad")
    store = create_state_storage(TableNames.of_team(scope).storage_name, tmp_path, scope)
    session = new_scope_session(session_id=SQUAD, scope=scope)
    persist = persist_to(store, session)
    runtime_paths = test_runtime_paths(tmp_path)
    runtime_paths.storage_root.mkdir(exist_ok=True)

    def context(run_id: str) -> RunContext:
        return RunContext(run_id=run_id, session=session, user_id=REQUESTER, runtime_paths=runtime_paths)

    async def resume(paused: TeamRunRecord, agent: str | None, call: ApprovalCall) -> TeamRunRecord:
        _, record = await collect(
            resume_team(
                replace(team, members=(replace(checker_member),)),
                paused,
                build_resume_request(paused=paused.messages, summary=None, history=[]),
                context=context,
                approved={(agent, call.tool_call_id): call},
                persist=persist,
            ),
        )
        return record

    await collect(start_team(team, prompt("Go"), ctx=context("team-run"), persist=persist))
    sdk.sandboxes[sandbox_id].files.update({root: "root", project: "before"})
    paused = store.get_run("team-run")
    assert isinstance(paused, TeamRunRecord)
    assert paused.metadata is None
    [child] = paused.member_responses  # SQLite loads this from the child's own row.
    checkpoint = await aload_toolkit_run_state(runtime_paths, session_id=SQUAD, run_id=child.run_id, agent_id="checker")
    assert checkpoint is not None
    assert checkpoint["daytona"]["working_directory"] == "/home/daytona/project"
    if missing:
        await adelete_toolkit_run_state(runtime_paths, session_id=SQUAD, run_id=child.run_id)
    if missing == "legacy":
        await adelete_toolkit_run_state(runtime_paths, session_id=SQUAD, run_id=paused.run_id)

    approved = replace(approval("write", "daytona_files", write, agent="checker"), toolkit_name="daytona")
    completed = await resume(paused, "checker", approved)

    stored = store.get_run(child.run_id)
    assert isinstance(stored, RunRecord)
    assert stored.status is RunStatus.completed
    assert stored.metadata is None
    assert (
        await aload_toolkit_run_state(runtime_paths, session_id=SQUAD, run_id=child.run_id, agent_id="checker") is None
    )
    write_result = next(tool for tool in stored.tools or () if tool.tool_call_id == "write")
    _, fresh = completed.ended_member_runs
    assert fresh.tools is not None
    [read_result] = fresh.tools
    if missing:
        refusal = "no valid sandbox state checkpoint"
        assert refusal in json.loads(str(write_result.result))["message"]
        assert refusal in json.loads(str(read_result.result))["message"]
        assert completed.status is RunStatus.paused
        completed = await resume(completed, None, approval("math", "multiply", math, agent="squad"))
        tools = completed.ended_member_runs[-1].tools
        assert tools is not None
        [after_pause] = tools
        assert refusal in json.loads(str(after_pause.result))["message"]
    else:
        assert read_result.result == "updated"
    assert completed.status is RunStatus.completed
    assert sdk.sandboxes[sandbox_id].files == {root: "root", project: "before" if missing else "updated"}
    assert sdk.lookups == [sandbox_id] * (int(pinned) if missing else 3)
    assert sdk.created == ([] if pinned else [sandbox_id])


@pytest.mark.asyncio
async def test_two_fresh_member_runs_share_the_same_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    """A new delegation within the team reply reuses the fresh member's cwd and sandbox."""
    sdk = FakeDaytona(monkeypatch)
    leader = scripted(
        "leader",
        calls(tool_call("delegate_task_to_member", "open", member_id="checker", task="Open the project.")),
        calls(tool_call("delegate_task_to_member", "write", member_id="checker", task="Write in that directory.")),
        answer("Done."),
    )
    checker = scripted(
        "checker",
        calls(tool_call("daytona_run", "cd", action="shell", command="cd project")),
        answer("Opened."),
        calls(tool_call("daytona_files", "write", action="create_file", path="fresh.txt", content="written")),
        answer("Written."),
    )

    team = team_spec("squad", "Squad", leader, "You lead.", (_checker(checker),))
    scope = HistoryScope(kind="team", scope_id="squad")
    session = new_scope_session(session_id=SQUAD, scope=scope)
    _, completed = await collect(start_team(team, prompt("Go"), ctx=RunContext(run_id="team-run", session=session)))

    assert completed.status is RunStatus.completed
    [sandbox_id] = sdk.created
    assert sdk.sandboxes[sandbox_id].files == {"/home/daytona/project/fresh.txt": "written"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("pauses", "legacy"), [(1, False), (2, False), (1, True)], ids=["single", "chained", "legacy"])
async def test_completed_member_state_survives_another_members_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pauses: int,
    legacy: bool,
) -> None:
    """A completed Daytona delegation carries its state through other members' pauses without building early."""
    sdk = FakeDaytona(monkeypatch)
    leader = scripted(
        "leader",
        calls(tool_call("delegate_task_to_member", "open", member_id="checker", task="Open the project.")),
        calls(tool_call("delegate_task_to_member", "math", member_id="math", task="Multiply.")),
        calls(tool_call("delegate_task_to_member", "write", member_id="checker", task="Write the file.")),
        answer("Done."),
    )
    checker = scripted(
        "checker",
        calls(tool_call("daytona_run", "cd", action="shell", command="cd project")),
        answer("Opened."),
        calls(tool_call("daytona_files", "write", action="create_file", path="state.txt", content="written")),
        answer("Finished."),
    )
    arguments = {"a": 2, "b": 3}
    math = scripted(
        "math",
        *(calls(tool_call("multiply", f"multiply-{i}", **arguments)) for i in range(pauses)),
        answer("Done."),
    )
    team = team_spec(
        "squad",
        "Squad",
        leader,
        "You lead.",
        (_checker(checker), member("math", "Math", math, calculator(gate_multiply=True))),
    )
    scope = HistoryScope(kind="team", scope_id="squad")
    store = create_state_storage(TableNames.of_team(scope).storage_name, tmp_path, scope)
    session = new_scope_session(session_id=SQUAD, scope=scope)
    persist = persist_to(store, session)
    paths = test_runtime_paths(tmp_path)

    def context(run_id: str) -> RunContext:
        return RunContext(run_id=run_id, session=session, user_id=REQUESTER, runtime_paths=paths)

    _, result = await collect(start_team(team, prompt("Go"), ctx=context("team-run"), persist=persist))
    for i in range(pauses):
        assert result.status is RunStatus.paused
        stored = store.load_session(SQUAD)
        assert stored is not None
        paused = next(run for run in stored.runs if isinstance(run, TeamRunRecord) and run.run_id == result.run_id)
        paused, _ = hydrate_team_member_runs(paused, stored.runs)
        assert sdk.created == ["auto1"]
        checkpoint = await aload_toolkit_run_state(paths, session_id=SQUAD, run_id=paused.run_id, agent_id=None)
        assert checkpoint is not None
        assert checkpoint["team:members"]["checker"]["daytona"]["working_directory"] == "/home/daytona/project"
        if legacy:
            await adelete_toolkit_run_state(paths, session_id=SQUAD, run_id=paused.run_id)
        call_id = f"multiply-{i}"
        _, result = await collect(
            resume_team(
                replace(team, members=tuple(replace(item) for item in team.members)),
                paused,
                build_resume_request(paused=paused.messages, summary=None, history=[]),
                context=context,
                approved={("math", call_id): approval(call_id, "multiply", arguments, agent="math")},
                persist=persist,
            ),
        )

    assert result.status is RunStatus.completed
    assert sdk.created == ["auto1"]
    files = sdk.sandboxes["auto1"].files
    if legacy:
        assert not files
        assert not sdk.lookups
        [write] = result.ended_member_runs[-1].tools or ()
        assert "no valid sandbox state checkpoint" in json.loads(str(write.result))["message"]
    else:
        assert files == {"/home/daytona/project/state.txt": "written"}
        assert sdk.lookups == ["auto1"]


@pytest.mark.asyncio
async def test_first_approved_member_call_shares_sandbox_with_next_delegation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sandbox created by the first approved call remains available to the member in this reply."""
    sdk = FakeDaytona(monkeypatch)
    write = {"action": "create_file", "path": "state.txt", "content": "from-approved"}
    leader = scripted(
        "leader",
        calls(tool_call("delegate_task_to_member", "delegate-write", member_id="checker", task="Write the file.")),
        calls(tool_call("delegate_task_to_member", "delegate-read", member_id="checker", task="Read the file.")),
        answer("Done."),
    )
    checker = scripted(
        "checker",
        calls(tool_call("daytona_files", "write", **write)),
        answer("Written."),
        calls(tool_call("daytona_inspect", "read", action="read_file", path="state.txt")),
        answer("Read."),
    )
    checker_member = _checker(checker, gated_action="create_file")
    team = team_spec("squad", "Squad", leader, "You lead.", (checker_member,))
    session = new_scope_session(session_id=SQUAD, scope=HistoryScope(kind="team", scope_id="squad"))
    paths = test_runtime_paths(tmp_path)
    paths.storage_root.mkdir(exist_ok=True)

    def context(run_id: str) -> RunContext:
        return RunContext(run_id=run_id, session=session, user_id=REQUESTER, runtime_paths=paths)

    _, paused = await collect(start_team(team, prompt("Go"), ctx=context("team-run")))
    assert paused.status is RunStatus.paused
    assert not sdk.created
    approved = replace(approval("write", "daytona_files", write, agent="checker"), toolkit_name="daytona")
    _, completed = await collect(
        resume_team(
            replace(team, members=(replace(checker_member),)),
            paused,
            build_resume_request(paused=paused.messages, summary=None, history=[]),
            context=context,
            approved={("checker", "write"): approved},
        ),
    )
    assert completed.status is RunStatus.completed
    [sandbox_id] = sdk.created
    assert sdk.lookups == [sandbox_id]
    _, fresh = completed.ended_member_runs
    assert [tool.result for tool in fresh.tools or ()] == ["from-approved"]


@pytest.mark.asyncio
async def test_member_retry_keeps_daytona_directory_after_resumed_model_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model error after the approved cd does not undo it for the leader's next delegation."""
    sdk = FakeDaytona(monkeypatch)
    sandbox = sdk.add_sandbox("checker-sandbox")
    cd = {"action": "change_directory", "path": "project"}
    leader = scripted(
        "leader",
        calls(tool_call("delegate_task_to_member", "open", member_id="checker", task="Open the project.")),
        calls(tool_call("delegate_task_to_member", "retry", member_id="checker", task="Write in the project.")),
        answer("Done."),
    )

    async def fail_model_request() -> None:
        msg = "checker provider unavailable"
        raise ProviderError(msg, provider="Synthetic")

    checker = scripted(
        "checker",
        calls(tool_call("daytona_files", "cd", **cd)),
        [Await(fail_model_request)],
        calls(tool_call("daytona_files", "write", action="create_file", path="state.txt", content="written")),
        answer("Written."),
    )
    checker_member = _checker(checker, sandbox_id=sandbox.id, gated_action="change_directory")
    team = team_spec("squad", "Squad", leader, "You lead.", (checker_member,))
    session = new_scope_session(session_id=SQUAD, scope=HistoryScope(kind="team", scope_id="squad"))
    paths = test_runtime_paths(tmp_path)

    def context(run_id: str) -> RunContext:
        return RunContext(run_id=run_id, session=session, user_id=REQUESTER, runtime_paths=paths)

    _, paused = await collect(start_team(team, prompt("Go"), ctx=context("team-run")))
    assert paused.status is RunStatus.paused
    approved = replace(approval("cd", "daytona_files", cd, agent="checker"), toolkit_name="daytona")
    _, completed = await collect(
        resume_team(
            replace(team, members=(replace(checker_member),)),
            paused,
            build_resume_request(paused=paused.messages, summary=None, history=[]),
            context=context,
            approved={("checker", "cd"): approved},
        ),
    )

    assert completed.status is RunStatus.completed
    failed, fresh = completed.ended_member_runs
    assert (failed.status, fresh.status) == (RunStatus.error, RunStatus.completed)
    [changed_directory] = failed.tools or ()
    assert changed_directory.result == "Changed directory to: /home/daytona/project"
    assert sandbox.files == {"/home/daytona/project/state.txt": "written"}
    assert not sdk.created
