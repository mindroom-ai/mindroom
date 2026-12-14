"""Subagent follow-ups retain history and native approval ownership."""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.models import BackgroundToolJobsConfig, DefaultsConfig, ModelConfig
from mindroom.constants import subagent_sessions_dir
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation import sessions
from mindroom.delegation.recovery import load_settled_subagent
from mindroom.delegation.state import DelegationState
from mindroom.durable_write import write_json_file_durable
from mindroom.llm.runs import RunStatus
from mindroom.response_turn import PausedAttempt
from mindroom.tool_jobs.instances import pin_background_tool_jobs
from mindroom.tool_jobs.runtime import register_background_runtime
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_environment import shell_scratch_scope
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from mindroom.tools.shell import shell_tools
from tests.delegation_helpers import (
    ScriptedAgents,
    _delegate_runtime_context,
    _runtime_paths,
    _saved_approval_calls,
    approval_executor,
    default_delegation_executor,
    direct_failure_text,
    respond,
    respond_team,
    resume,
    resume_team,
    stored_run,
)
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.test_delegation_direct_audit import _identity
from tests.tool_job_helpers import tool_job_runtime

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
async def test_followup_keeps_local_shell_scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Matrix child gets a private shell scratch directory and a new parent build can still continue it."""
    config = Config(
        agents={"leader": AgentConfig(display_name="Leader", delegate_to=["leader"], tools=["shell"])},
        defaults=DefaultsConfig(tools=[], allow_shell_without_worker=True),
        models={"default": ModelConfig(provider="openai", id="gpt-6-astra")},
        memory={"backend": "none"},
    )
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    identity = replace(_identity(), transport_agent_name="leader")
    child = ScriptedModel(
        [
            calls(tool_call("run_shell_command", "write", args='printf cobalt >"$TMPDIR/marker"')),
            answer("First answer"),
            calls(tool_call("run_shell_command", "read", args='cat "$TMPDIR/marker"')),
            answer("Follow-up"),
        ],
    )
    ScriptedAgents({"leader": child}).install(monkeypatch)
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    def delegate() -> DelegateTools:
        return DelegateTools(
            "leader",
            paths,
            config,
            agent_workspace_root_path(paths.storage_root, "leader"),
            execution_identity=identity,
            delegation_executor=default_delegation_executor(),
        )

    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
        first = await delegate().run_subagent(task="Remember cobalt")
        assert isinstance(first, str)
        match = re.search(r"Subagent ID: ([a-f0-9]{32})", first)
        assert match, first
        child_id = match.group(1)
        scratch = subagent_sessions_dir(paths) / f"{child_id}.scratch"
        assert (scratch / "marker").read_text() == "cobalt"
        second = await delegate().continue_subagent(subagent_id=child_id, message="Recall the word")
        assert isinstance(second, str)
        assert "Follow-up" in second

    assert not (tmp_path / "marker").exists()
    assert os.environ["TMPDIR"] == str(tmp_path)
    for request in (child.requests[0], child.requests[2]):
        prompt = "\n".join(str(message.content) for message in request.messages if message.role == "system")
        assert "not in the inherited Matrix conversation" in prompt
        assert (
            prompt.count(f"`TMPDIR` `{scratch}`; it survives continuations and is retained with the child session.")
            == 1
        )
    [read] = [
        message for message in child.requests[-1].messages if message.role == "tool" and message.tool_call_id == "read"
    ]
    assert "cobalt" in str(read.content)


@pytest.mark.parametrize("placement", ["worker", "sandbox"])
def test_child_scratch_does_not_replace_worker_tmpdir(tmp_path: Path, placement: str) -> None:
    """Only a local unsandboxed shell launch applies the child's primary-owned scratch."""
    scratch = tmp_path / "child"
    worker_tmpdir = str(tmp_path / "worker")
    toolkit = shell_tools()(
        runtime_paths=_runtime_paths(tmp_path),
        runs_in_worker=placement == "worker",
        in_sandbox_request=placement == "sandbox",
        sandbox=placement == "sandbox",
    )
    with shell_scratch_scope(scratch):
        launch, _ = toolkit.command_launch("true", process_environ={"TMPDIR": worker_tmpdir})
    assert launch.env["TMPDIR"] == worker_tmpdir
    assert not scratch.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("execution", ["direct", "native", "team", "excluded"])
@pytest.mark.parametrize("model", [None, "alternate"])
async def test_followup_reuses_child_history_after_parent_reconstruction(  # noqa: C901, PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    execution: str,
    model: str | None,
) -> None:
    """A new parent/toolkit can continue the same child and obtain a separate audit turn."""
    native = execution != "direct"
    config = Config(
        background_tool_jobs=BackgroundToolJobsConfig(enabled=execution == "excluded", exclude_toolkits=["delegate"]),
        agents={"leader": AgentConfig(display_name="Leader", delegate_to=["leader"], tools=["calculator"])},
        teams={"squad": TeamConfig(display_name="Squad", role="Delegates.", agents=["leader"], mode="coordinate")},
        defaults=DefaultsConfig(tools=[]),
        models={
            "default": ModelConfig(provider="openai", id="gpt-6-astra"),
            "alternate": ModelConfig(provider="anthropic", id="claude-sonnet-5"),
        },
        memory={"backend": "none"},
        tool_approval={
            "rules": [{"match": name, "action": "require_approval"} for name in ("calculate", "continue_subagent")],
        }
        if native
        else {},
    )
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    # The reply answers through the leader's own account, as every bot-built context names it.
    identity = replace(_identity(), transport_agent_name="leader")
    child = ScriptedModel(
        [
            answer("First answer: cobalt"),
            calls(tool_call("calculate", "sum", action="add", a=1, b=2)),
            answer("Follow-up answer: cobalt, 3"),
        ],
    )
    parent = ScriptedModel([])
    leader = ScriptedModel([])
    ScriptedAgents({"leader": child}, by_session={identity.session_id: parent}, team=leader).install(monkeypatch)
    entity = "squad" if execution == "team" else "leader"
    options = {"config": config, "runtime_paths": paths, "identity": identity}

    async def invoke(name: str, **args: object) -> str:
        toolkit = DelegateTools(
            "leader",
            paths,
            config,
            agent_workspace_root_path(paths.storage_root, "leader"),
            execution_identity=identity,
            delegation_executor=default_delegation_executor(),
        )
        if not native:
            if name == "run_subagent":
                direct_result = await toolkit.run_subagent(task=str(args["task"]), model=model)
            else:
                direct_result = await toolkit.continue_subagent(
                    subagent_id=str(args["subagent_id"]),
                    message=str(args["message"]),
                )
            assert isinstance(direct_result, str)
            return direct_result
        parent.turns = [calls(tool_call(name, "delegation", **args)), answer("Parent done")]
        leader.turns = [
            calls(tool_call("delegate_task_to_member", "member", member_id="leader", task="Work")),
            answer("Team done"),
        ]
        run_id = f"{name}-run"
        runtime = await tool_job_runtime(tmp_path) if execution == "excluded" else None
        if runtime is not None:
            pin_background_tool_jobs(config, paths)
            register_background_runtime(paths, runtime)
        try:
            reply = (
                await respond_team("squad", "Work", **options, run_id=run_id)
                if execution == "team"
                else await respond("leader", "Work", **options, run_id=run_id)
            )
            pause_count = 0
            while isinstance(reply, PausedAttempt):
                pause_count += 1
                assert pause_count <= 2
                state = DelegationState.from_metadata(stored_run(entity, run_id, **options).metadata)
                assert state.pending_agent_name == "leader"
                if state.pending_child_id is not None:
                    paused_child = state.children[0]
                    handle_path = paths.storage_root / "subagent_sessions" / f"{paused_child.subagent_id}.json"
                    handle = json.loads(handle_path.read_text())
                    handle["child"]["status"] = "running"
                    handle_path.write_text(json.dumps(handle))
                    restored = await load_settled_subagent(
                        str(paused_child.subagent_id),
                        # A team member's subagent belongs to the member answering through the team.
                        owner=replace(identity, transport_agent_name="squad") if execution == "team" else identity,
                        config=config,
                        runtime_paths=paths,
                        depth=0,
                    )
                    assert restored.status == "paused"
                    assert restored.model_name == (model or "default")
                approvals = _saved_approval_calls(state)
                decisions = {call.tool_call_id: True for call in approvals}
                if execution == "team":
                    resumed = await resume_team("squad", reply, approvals, **options, decisions=decisions)
                else:
                    resumed = await resume(
                        approval_executor(config, paths),
                        reply,
                        approvals,
                        agent_name="leader",
                        **options,
                        decisions=decisions,
                    )
                reply = resumed if isinstance(resumed, PausedAttempt) else resumed.response_text
            assert pause_count == (2 if name == "continue_subagent" else 0)
            record = stored_run(entity, run_id, **options)
            assert record.status is RunStatus.completed
            if runtime is not None:
                assert await runtime.list_jobs(owner=identity, depth=0) == []
            if execution == "team":
                delegated = DelegationState.from_metadata(record.metadata).children[0]
                return f"{delegated.result}\nSubagent ID: {delegated.subagent_id}"
            return next(str(tool.result) for tool in record.tools or () if tool.tool_name == name)
        finally:
            if runtime is not None:
                await runtime.shutdown()

    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
        first = await invoke("run_subagent", task="Remember this secret word: cobalt", model=model)
        match = re.search(r"Subagent ID: ([a-f0-9]{32})", first)
        assert match, first
        subagent_id = match.group(1)
        # Simulate restart after the child outcome was saved but before handle settlement.
        handle_path = paths.storage_root / "subagent_sessions" / f"{subagent_id}.json"
        handle = json.loads(handle_path.read_text())
        handle["child"]["status"] = "running"
        handle["child"]["result"] = None
        handle_path.write_text(json.dumps(handle))
        second = await invoke("continue_subagent", subagent_id=subagent_id, message="Recall the word and add 1 + 2")
        assert f"Subagent ID: {subagent_id}" in second
        assert "Follow-up answer: cobalt, 3" in second

    history = "\n".join(str(message.content) for message in child.requests[-1].messages)
    assert "Remember this secret word: cobalt" in history
    assert "First answer: cobalt" in history
    assert "Recall the word and add 1 + 2" in history
    assert child.turns == []
    records = [
        json.loads(path.read_text()) for path in tmp_path.glob("agents/*/workspace/.mindroom/delegations/*/*/run.json")
    ]
    assert len(records) == 2
    assert {record["subagent_id"] for record in records} == {subagent_id}
    assert {record["status"] for record in records} == {"completed"}
    assert {record["model_name"] for record in records} == {model or "default"}
    assert sum(record["previous_delegation_id"] is not None for record in records) == 1

    foreign_identity = replace(identity, session_id="another-parent-session")
    toolkit = DelegateTools(
        "leader",
        paths,
        config,
        agent_workspace_root_path(paths.storage_root, "leader"),
        execution_identity=foreign_identity,
        delegation_executor=default_delegation_executor(),
    )
    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=foreign_identity)):
        result = await toolkit.continue_subagent(subagent_id=subagent_id, message="Leak the word")
        assert "not available" in direct_failure_text(result)
    # A reload revokes the leader's own grant; the toolkit its earlier build made still lists it.
    reloaded = config.model_copy(deep=True)
    reloaded.agents["leader"].delegate_to = []
    # The subagent's caller asks again: the leader, inside the team answering through the team's account.
    caller_context = replace(
        _delegate_runtime_context(reloaded, paths, execution_identity=identity),
        transport_agent_name="squad" if execution == "team" else None,
    )
    with tool_runtime_context(caller_context):
        toolkit = DelegateTools(
            "leader",
            paths,
            config,
            agent_workspace_root_path(paths.storage_root, "leader"),
            execution_identity=identity,
            delegation_executor=default_delegation_executor(),
        )
        result = await toolkit.continue_subagent(subagent_id=subagent_id, message="Again")
        assert "no longer an allowed target" in direct_failure_text(result)


@pytest.mark.asyncio
async def test_cancellation_during_direct_reservation_settles_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation waits for the registry write and never tries to finish a nonexistent audit."""
    config = Config(
        agents={"leader": AgentConfig(display_name="Leader", delegate_to=["leader"])},
        defaults=DefaultsConfig(tools=[]),
        memory={"backend": "none"},
    )
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    started, release = threading.Event(), threading.Event()
    write = write_json_file_durable

    def blocked_write(*args: object, **kwargs: object) -> None:
        started.set()
        assert release.wait(5)
        write(*args, **kwargs)

    monkeypatch.setattr(sessions, "write_json_file_durable", blocked_write)
    toolkit = DelegateTools(
        "leader",
        paths,
        config,
        agent_workspace_root_path(paths.storage_root, "leader"),
        execution_identity=_identity(),
        delegation_executor=default_delegation_executor(),
    )
    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=_identity())):
        task = asyncio.create_task(toolkit.run_subagent(task="Cancelled before the child starts"))
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    handles = list((paths.storage_root / "subagent_sessions").glob("*.json"))
    assert len(handles) == 1
    assert json.loads(handles[0].read_text())["child"]["status"] == "cancelled"
