"""Daytona checkpoints on team member runs across a stored approval resume."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.agent_loop.model_loop import EMPTY_REQUEST, NO_HOOKS
from mindroom.agent_loop.spec import AgentSpec, RunContext
from mindroom.constants import TOOLKIT_RUN_STATE_KEY
from mindroom.history.request_messages import build_resume_request
from mindroom.history.storage import new_scope_session
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord
from mindroom.session_storage.agent_storage import create_state_storage
from mindroom.session_storage.schema import TableNames
from mindroom.session_storage.store import persist_to
from mindroom.teams.spec import MemberBuild, TeamMember
from mindroom.tool_system.tool_function import ToolGate
from mindroom.tool_system.toolkit_run_state import run_state_checkpoint
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tools.daytona import _DaytonaTools
from tests.daytona_helpers import FakeDaytona
from tests.fakes.scripted_model import answer, calls, tool_call
from tests.teams.squad import REQUESTER, SQUAD, approval, collect, prompt, resume_team, scripted, start_team, team_spec

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=["checkpoint", "legacy"])
async def test_team_member_daytona_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy: bool) -> None:
    """Resume a stored child, then delegate fresh work to that same member without inheriting its cwd or refusal."""
    sdk = FakeDaytona(monkeypatch)
    sandbox = sdk.add_sandbox("checker-sandbox")
    root, project = "/home/daytona/state.txt", "/home/daytona/project/state.txt"
    sandbox.files.update({root: "root", project: "before"})
    write = {"action": "create_file", "path": "state.txt", "content": "updated"}
    leader = scripted(
        "leader",
        calls(tool_call("delegate_task_to_member", "delegate-write", member_id="checker", task="Write the file.")),
        calls(tool_call("delegate_task_to_member", "delegate-read", member_id="checker", task="Read the file.")),
        answer("Done."),
    )
    checker = scripted(
        "checker",
        calls(tool_call("daytona_run", "cd", action="shell", command="cd project")),
        calls(tool_call("daytona_files", "write", **write)),
        answer("Resumed."),
        calls(tool_call("daytona_inspect", "read", action="read_file", path="state.txt")),
        answer("Read."),
    )

    def build() -> MemberBuild:
        daytona = _DaytonaTools(api_key="test-key", sandbox_id=sandbox.id)
        adapted = adapt_toolkit(daytona, key="daytona")
        adapted = replace(
            adapted,
            functions=tuple(
                replace(fn, gate=ToolGate.POLICY) if fn.name == "daytona_files" else fn for fn in adapted.functions
            ),
            run_state=run_state_checkpoint(daytona, authored_name="daytona", registered_name="daytona"),
        )
        return MemberBuild(
            spec=AgentSpec(id="checker", name="Checker", model=checker, system_messages=(), toolkits=(adapted,)),
            new_hooks=lambda: NO_HOOKS,
            request_template=EMPTY_REQUEST,
            toolkit_owners={("checker", fn.name): "daytona" for fn in adapted.functions},
        )

    member = TeamMember(id="checker", name="Checker", role="Check files", build=build)
    team = team_spec("squad", "Squad", leader, "You lead.", (member,))
    scope = HistoryScope(kind="team", scope_id="squad")
    store = create_state_storage(TableNames.of_team(scope).storage_name, tmp_path, scope)
    session = new_scope_session(session_id=SQUAD, scope=scope)
    persist = persist_to(store, session)

    def context(run_id: str) -> RunContext:
        return RunContext(run_id=run_id, session=session, user_id=REQUESTER)

    await collect(start_team(team, prompt("Go"), ctx=context("team-run"), persist=persist))
    paused = store.get_run("team-run")
    assert isinstance(paused, TeamRunRecord)
    assert paused.metadata is None
    [child] = paused.member_responses  # SQLite loads this from the child's own row.
    checkpoint = (child.metadata or {})[TOOLKIT_RUN_STATE_KEY]
    assert checkpoint["toolkits"]["daytona"]["working_directory"] == "/home/daytona/project"
    if legacy:
        child.metadata = None  # Emulate a pause saved before toolkit checkpoints existed.

    approved = replace(approval("write", "daytona_files", write, agent="checker"), toolkit_name="daytona")
    _, completed = await collect(
        resume_team(
            replace(team, members=(replace(member),)),
            paused,
            build_resume_request(paused=paused.messages, summary=None, history=[]),
            context=context,
            approved={("checker", "write"): approved},
            persist=persist,
        ),
    )

    assert completed.status is RunStatus.completed
    stored = store.get_run(child.run_id)
    assert isinstance(stored, RunRecord)
    assert stored.status is RunStatus.completed
    assert stored.metadata is None
    _, fresh = completed.ended_member_runs
    assert [tool.result for tool in fresh.tools or ()] == ["root"]
    assert sandbox.files == {root: "root", project: "before" if legacy else "updated"}
    assert sdk.lookups == [sandbox.id] * (2 if legacy else 3)
    assert not sdk.created
