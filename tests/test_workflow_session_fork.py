"""Workflow session forks replay typed tool history without executing it again."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from typing import TYPE_CHECKING
from unittest.mock import DEFAULT, Mock

import pytest

import mindroom.workflow as sdk
from mindroom.config.models import ToolConfigEntry
from mindroom.delegation.background import delegation_child
from mindroom.delegation.state import SPENT_RUNS_KEY, child_execution_identity
from mindroom.delegation.storage import open_child_storage
from mindroom.history.storage import update_pruned_tool_outputs
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import EVENT_DELEGATION_BEFORE_DISPATCH
from mindroom.llm.runs import RunStatus
from mindroom.script_runs.models import ScriptRunState
from mindroom.script_runs.reasons import PLUGIN_TOOLS_CHANGED
from mindroom.session_storage import store as conversation_store
from mindroom.session_storage.store import delete_runs_in_transaction
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.workflow_runs.models import NodeProtection
from mindroom.workflow_runs.session_forks import FORK_SEED
from mindroom.workflow_runs.store import WorkflowRunStoreError
from mindroom.workflow_runs.structured import SCHEMA_TURNS
from tests.fakes.scripted_model import Await, answer, calls, tool_call, usage
from tests.minimal_agent_fixtures import agent_cli_api, install_scripted_shell  # noqa: F401 - shared fixture
from tests.scripted_agent_helpers import registered_toolkit
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.plugins import publish_hook_plugin
from tests.workflow_fork_helpers import ask, assert_tool_history, configure_model_switch, fork
from tests.workflow_fork_helpers import stack as stack  # noqa: PLC0414 - pytest registers the imported fixture
from tests.workflow_helpers import FakeWorkflowGateway, NodeFailed, completed, sdk_env

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.hooks.context import DelegationBeforeDispatchContext
    from mindroom.llm.provider import ModelRequest
    from mindroom.workflow_runs.models import WorkflowNode
    from tests.workflow_helpers import WorkflowStack


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("minimal", [False, True], ids=["standard", "minimal"])
async def test_forks_replay_tool_messages_and_continue_independently(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    minimal: bool,
) -> None:
    """A tool-only fact reaches both provider requests; later parent and sibling facts do not."""
    sentinel = "invented-cobalt-6038"
    stack.counting_tool.answers.append(sentinel)

    async def invented_result(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        stack.counting_tool.calls += 1
        return sentinel

    if minimal:
        install_scripted_shell(monkeypatch, invented_result)
    original_call = (
        tool_call("bash", "original-call", command="invented-test-result")
        if minimal
        else tool_call("answer", "original-call")
    )
    model = stack.child_script(
        calls(original_call, metrics=usage(10, 1)),
        answer("Done investigating", usage(11, 1)),
        answer("parent-private-answer", usage(12, 1)),
        answer("first-branch-result", usage(13, 1)),
        answer("second-branch-result", usage(14, 1)),
        answer("followup-result", usage(15, 1)),
    )
    await stack.result("@0", "session", {"name": "researcher", "minimal": minimal})
    assert await stack.result("@1", "turn", ask("@0", 1, "Investigate")) == "Done investigating"
    assert [(m.tool_call_id, m.content) for m in model.requests[1].messages if m.role == "tool"] == [
        ("original-call", sentinel),
    ]
    await stack.result("@2", "session", fork("@0", 1, "branch-a"))
    await stack.result("@3", "session", fork("@0", 1, "branch-b"))
    assert len(model.requests) == 2
    await stack.result("@4", "turn", ask("@0", 2, "parent-private-prompt"))
    alpha_answer, beta_answer = await asyncio.gather(
        stack.result("@5", "turn", ask("@2", 1, "branch-alpha-prompt")),
        stack.result("@6", "turn", ask("@3", 1, "branch-beta-prompt")),
    )
    assert {alpha_answer, beta_answer} == {"first-branch-result", "second-branch-result"}
    await stack.result("@7", "turn", ask("@2", 2, "alpha-followup-prompt"))

    for request in model.requests[3:5]:
        if "branch-alpha-prompt" in _users(request)[-1]:
            own, sibling = "branch-alpha-prompt", "branch-beta-prompt"
        else:
            own, sibling = "branch-beta-prompt", "branch-alpha-prompt"
        assert_tool_history(request, original_call, sentinel, own, sibling, "parent-private")
    assert_tool_history(
        model.requests[-1],
        original_call,
        sentinel,
        "alpha-followup-prompt",
        "branch-beta-prompt",
        "parent-private",
    )
    if minimal:
        original_prompt = _users(model.requests[0])[-1]
        [original_date] = [
            message for message in model.requests[0].messages if "<mindroom_session_context>" in str(message.content)
        ]
        for request in model.requests[3:]:
            prompt_index = next(
                index for index, message in enumerate(request.messages) if message.content == original_prompt
            )
            replayed_date = request.messages[prompt_index + 1]
            assert replayed_date.from_history
            assert replayed_date.is_turn_context
            assert replayed_date.content == original_date.content
    followup_answers = [
        message.content
        for message in model.requests[-1].messages
        if message.role == "assistant" and not message.tool_calls
    ]
    assert followup_answers == ["Done investigating", alpha_answer]
    assert any("branch-alpha-prompt" in str(message.content) for message in model.requests[-1].messages)
    parent, a, b, followup = (delegation_child(stack.node_job(key)) for key in ("@1", "@5", "@6", "@7"))
    assert len({child.subagent_id for child in (parent, a, b)}) == 3
    assert len({child.session_id for child in (parent, a, b)}) == 3
    assert (a.session_id, a.subagent_id) == (followup.session_id, followup.subagent_id)
    assert stack.counting_tool.calls == 1
    storage = open_child_storage(stack.context.config, stack.context.runtime_paths, child_execution_identity(a))
    seeded, *_asked = storage.list_runs(a.session_id)
    assert seeded.run_id != parent.run_id
    assert not seeded.tools
    assert not seeded.provider_calls
    totals = stack.store.usage_summary(stack.run_id).totals
    assert (totals["input_tokens"], totals["output_tokens"]) == (75, 6)


def _node(stack: WorkflowStack, key: str) -> WorkflowNode:
    node = stack.store.get_node(stack.run_id, key)
    assert node is not None
    return node


def _users(request: ModelRequest) -> list[str]:
    return [
        str(message.content) for message in request.messages if message.role == "user" and not message.is_turn_context
    ]


@pytest.mark.asyncio
async def test_fork_of_empty_fork_stays_empty(stack: WorkflowStack) -> None:
    """A nested cut before either first ask inherits options, not the turns its ancestors make later."""
    model = stack.child_script(answer("root only"), answer("first branch only"), answer("nested"))
    await stack.result(
        "@0",
        "session",
        {"name": "root", "system": "Be brief.", "max_cost_usd": 1, "output_path": "root.txt"},
    )
    await stack.result("@1", "session", fork("@0", 0, "a"))
    await stack.result("@2", "session", fork("@1", 0, "b"))
    assert not model.requests
    for key, session, text in (("@3", "@0", "root"), ("@4", "@1", "first branch"), ("@5", "@2", "nested")):
        await stack.result(key, "turn", ask(session, 1, text))
    assert len(_users(model.requests[-1])) == 1
    assert "nested" in _users(model.requests[-1])[0]
    child = delegation_child(stack.node_job("@5"))
    assert child.persona is not None
    assert child.persona.system_prompt == "Be brief."
    assert child.max_cost_usd == 1
    (output,) = stack.tmp_path.rglob("root.txt")
    assert output.read_text() == "root only"


@pytest.mark.asyncio
async def test_fork_rejects_busy_unknown_stale_and_untrusted_source(stack: WorkflowStack) -> None:
    """Registration cannot enter a live turn, read a foreign identity, or inject its own options."""
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        entered.set()
        await release.wait()

    stack.child_script((Await(hold), *answer("complete")))
    await stack.result("@0", "session", {"name": "root"})
    pending = await stack.submit("@1", "turn", ask("@0", 1, "run"))
    try:
        await asyncio.wait_for(entered.wait(), SETTLE_TIMEOUT_SECONDS)
        with pytest.raises(NodeFailed, match="already in a turn"):
            await stack.result("@2", "session", fork("@0", 1, "busy"))
    finally:
        release.set()
    assert (await stack.settled(pending)).result == "complete"
    for index, (args, diagnostic) in enumerate(
        (
            (fork("@99", 0, "missing"), "unknown or stale"),
            (fork("@0", 0, "stale"), "stale session turn boundary"),
            (fork("@0", 2, "unsettled"), "settled turn history"),
            (fork("@0", 1, "root"), "different name"),
            (fork("@0", 1, "forged") | {"session_id": "foreign", "tools": ["shell"]}, "settled turn number"),
        ),
        start=3,
    ):
        with pytest.raises(NodeFailed, match=diagnostic):
            await stack.result(f"@{index}", "session", args)


@pytest.mark.asyncio
async def test_removed_history_cannot_be_seeded_after_registration(stack: WorkflowStack) -> None:
    """Removing the actual replay row prevents both a new cut and using an already registered cut."""
    model = stack.child_script(answer("summary"))
    await stack.result("@0", "session", {"name": "root"})
    await stack.result("@1", "turn", ask("@0", 1, "find a fact"))
    await stack.result("@2", "session", fork("@0", 1, "branch"))
    child = delegation_child(stack.node_job("@1"))
    storage = open_child_storage(stack.context.config, stack.context.runtime_paths, child_execution_identity(child))
    with storage.transaction(write=True, session_id=child.session_id) as conn:
        assert delete_runs_in_transaction(conn, storage.names, [child.run_id], session_id=child.session_id) == {
            child.run_id,
        }
    with pytest.raises(NodeFailed, match="exact session history is unavailable"):
        await stack.result("@3", "session", fork("@0", 1, "other"))
    with pytest.raises(NodeFailed, match="exact session history is unavailable"):
        await stack.result("@4", "turn", ask("@2", 1, "what was it?"))
    assert len(model.requests) == 1
    assert _node(stack, "@4").handle is None


@pytest.mark.asyncio
@pytest.mark.parametrize("affected", ["parent-pruned", "branch-deleted"])
async def test_continuation_checks_branch_history_not_parent(stack: WorkflowStack, affected: str) -> None:
    """An active branch keeps its own history, but may not silently continue without its seed."""
    sentinel = "invented-orchid-4980"
    stack.counting_tool.answers.append(sentinel)
    call = tool_call("answer", "original-call")
    model = stack.child_script(
        calls(call),
        answer("Done investigating"),
        answer("Branch finding"),
        answer("Continued"),
        answer("Nested"),
    )
    await stack.result("@0", "session", {"name": "root"})
    await stack.result("@1", "turn", ask("@0", 1, "Investigate"))
    await stack.result("@2", "session", fork("@0", 1, "branch"))
    await stack.result("@3", "turn", ask("@2", 1, "Branch question"))
    child = delegation_child(stack.node_job("@1" if affected == "parent-pruned" else "@3"))
    storage = open_child_storage(stack.context.config, stack.context.runtime_paths, child_execution_identity(child))
    session = storage.load_session(child.session_id)
    assert session is not None
    inherited = session.runs[0]
    assert any(message.content == sentinel for message in inherited.messages)
    if affected == "parent-pruned":
        tool = next(message for message in inherited.messages if message.role == "tool")
        assert update_pruned_tool_outputs(storage, session=session, add_ids=[tool.id])
        await stack.result("@4", "turn", ask("@2", 2, "Branch follow-up"))
        assert_tool_history(model.requests[-1], call, sentinel, "Branch follow-up")
        # The seeded branch is also a valid source, independent of the pruned ancestor.
        await stack.result("@5", "session", fork("@2", 2, "nested"))
        await stack.result("@6", "turn", ask("@5", 1, "Nested question"))
        assert_tool_history(model.requests[-1], call, sentinel, "Nested question")
    else:
        with storage.transaction(write=True, session_id=session.session_id) as conn:
            assert delete_runs_in_transaction(conn, storage.names, [inherited.run_id], session_id=session.session_id)
        with pytest.raises(NodeFailed, match="exact session history is unavailable"):
            await stack.result("@4", "turn", ask("@2", 2, "Branch follow-up"))
        assert len(model.requests) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("affected", ["parent-pruned", "branch-pruned"])
async def test_rerun_first_branch_ask_uses_only_its_retained_inheritance(stack: WorkflowStack, affected: str) -> None:
    """Rerunning the first ask uses the branch's copy without reviving a pruned tool result or the old answer."""
    sentinel = "invented-iris-4281"
    stack.counting_tool.answers.append(sentinel)
    call = tool_call("answer", "original-call")
    model = stack.child_script(
        calls(call),
        answer("Done investigating"),
        answer("Discard this answer"),
        answer("New answer"),
    )
    prefix = (
        ("@0", "session", {"name": "root"}),
        ("@1", "turn", ask("@0", 1, "Investigate")),
        ("@2", "session", fork("@0", 1, "branch")),
    )
    for key, kind, args in prefix:
        await stack.result(key, kind, args)
    turn = ask("@2", 1, "Branch question")
    await stack.result("@3", "turn", turn)
    child = delegation_child(stack.node_job("@1" if affected == "parent-pruned" else "@3"))
    storage = open_child_storage(stack.context.config, stack.context.runtime_paths, child_execution_identity(child))
    session = storage.load_session(child.session_id)
    assert session is not None
    tool = next(message for message in session.runs[0].messages if message.role == "tool")
    assert update_pruned_tool_outputs(storage, session=session, add_ids=[tool.id])

    await stack.finish_attempt("first attempt")
    await stack.resume(stack.run_id, rerun=["n4"])
    for key, kind, args in prefix:
        assert (await stack.submit(key, kind, args)).cached
    if affected == "branch-pruned":
        with pytest.raises(NodeFailed, match="exact session history is unavailable"):
            await stack.result("@3", "turn", turn)
        assert len(model.requests) == 3
    else:
        assert await stack.result("@3", "turn", turn) == "New answer"
        assert_tool_history(model.requests[-1], call, sentinel, "Branch question")
        assert [m.content for m in model.requests[-1].messages if m.role == "assistant" and m.content] == [
            "Done investigating",
        ]
        assert FORK_SEED in _node(stack, "@2").links
        detail = json.loads(await stack.call("workflow_read", action="node", run_id=stack.run_id, node_id="n3"))
        assert FORK_SEED not in detail["links"]


@pytest.mark.asyncio
async def test_fork_keeps_tool_evidence_from_a_model_switch_predecessor(stack: WorkflowStack) -> None:
    """A settled SDK turn can contain several completed replay runs in order."""
    switch = configure_model_switch(stack)
    sentinel = "invented-azure-0682"
    stack.counting_tool.answers.append(sentinel)
    call = tool_call("answer", "original-call")
    model = stack.child_script(calls(call), calls(switch), answer("Done investigating"), answer("Extended"))
    await stack.result("@0", "session", {"name": "root", "model": "default"})
    await stack.result("@1", "turn", ask("@0", 1, "Investigate"))
    await stack.result("@2", "session", fork("@0", 1, "branch"))
    await stack.result("@3", "turn", ask("@2", 1, "Extend the finding"))
    for request in model.requests[-2:]:
        tool_messages = [message for message in request.messages if message.role == "tool"]
        assert [message.content for message in tool_messages if message.tool_call_id == "original-call"] == [sentinel]
        assert [c for message in request.messages for c in message.tool_calls or ()] == [call, switch]
    assert stack.counting_tool.calls == 1


@pytest.mark.asyncio
async def test_named_fork_can_move_earlier_on_edited_resume(stack: WorkflowStack) -> None:
    """An old same-name peer that the current attempt has not replayed cannot block admission."""
    await stack.result("@0", "session", {"name": "root"})
    await stack.result("@1", "value", {"op": "now"})
    await stack.result("@2", "session", fork("@0", 0, "branch"))
    await stack.finish_attempt("first attempt")
    await stack.resume(stack.run_id, source="def main(args): return 2")
    assert (await stack.submit("@0", "session", {"name": "root"})).cached
    assert (await stack.submit("@1", "session", fork("@0", 0, "branch"))).state == "completed"
    with pytest.raises(NodeFailed, match="needs its own peer name"):
        await stack.result("@3", "session", fork("@0", 0, "branch"))


@pytest.mark.asyncio
@pytest.mark.parametrize("recorded", [False, True], ids=["edited-cache", "protected-replay"])
async def test_replayed_fork_rechecks_peer_name_on_adoption(stack: WorkflowStack, recorded: bool) -> None:
    """After resume, a sibling can claim a name before the fork adopts its row in this attempt."""
    source, group = {"name": "root"}, {"op": "foreach"}
    members = {"members": ["/1:p0", "/1:p1"], "inputs": "ordered:test-input"}
    branch = fork("@0", 0, "branch")
    await stack.result("@0", "session", source)
    await stack.submit("@1", "group", group, members)
    await stack.result("/1:p0@0", "session", branch)
    await stack.result("/1:p1@0", "session", {"name": "branch" if recorded else "other"})
    # An ordinary spawn may share the name, and retrying an already registered fork is not admission.
    assert (await stack.submit("/1:p0@0", "session", branch)).state == "completed"

    if recorded:
        await stack.call(
            "workflow_write",
            action="amend",
            run_id=stack.run_id,
            source="def main(args): return 2",
            reason="Review",
        )
        await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
        assert await stack.maintain() == [stack.run_id]
        assert _node(stack, "/1:p0@0").protected is NodeProtection.RECOVERING
    else:
        await stack.finish_attempt("first attempt")
        await stack.resume(stack.run_id, source="def main(args): return 2")
    await stack.result("@0", "session", source)
    await stack.submit("@1", "group", group, members)
    await stack.result("/1:p1@0", "session", {"name": "branch"})
    saved = _node(stack, "/1:p0@0")
    with pytest.raises(WorkflowRunStoreError if recorded else NodeFailed, match="needs its own peer name"):
        await stack.result("/1:p0@0", "session", branch)
    refused = _node(stack, "/1:p0@0")
    if recorded:
        assert refused == saved
    else:
        assert (refused.name, refused.handle, refused.generation) == (None, None, saved.generation + 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("lost_fence", [True, False], ids=["lost-fence", "second-write-fails"])
async def test_fork_seed_requires_dispatch_ownership_and_all_rows(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    lost_fence: bool,
) -> None:
    """A lost dispatch fence or a failed second seed write leaves neither copied history nor a job."""
    model = stack.child_script(answer("first"), answer("second"), answer("branch"))
    await stack.result("@0", "session", {"name": "root"})
    await stack.result("@1", "turn", ask("@0", 1, "first question"))
    await stack.result("@2", "turn", ask("@0", 2, "second question"))
    await stack.result("@3", "session", fork("@0", 2, "branch"))
    parent = delegation_child(stack.node_job("@2"))
    storage = open_child_storage(stack.context.config, stack.context.runtime_paths, child_execution_identity(parent))
    retained = stack.jobs.retained_jobs()
    write = Mock(
        wraps=conversation_store._write_run,
        side_effect=None if lost_fence else [DEFAULT, sqlite3.OperationalError("test second seed write failure")],
    )
    monkeypatch.setattr(conversation_store, "_write_run", write)
    save_dispatched = stack.store.save_dispatched
    dispatches: list[tuple[str, int]] = []

    def fence(node: WorkflowNode, epoch: int, *, dirty_after: bool = True) -> WorkflowNode | None:
        dispatches.append((json.loads(node.links[FORK_SEED])["session_id"], write.call_count))
        return None if lost_fence else save_dispatched(node, epoch, dirty_after=dirty_after)

    monkeypatch.setattr(stack.store, "save_dispatched", fence)
    message = "before its agent started" if lost_fence else "could not save the copied history"
    try:
        with pytest.raises(NodeFailed, match=message) as failure:
            await stack.result("@4", "turn", ask("@3", 1, "branch question"))
    finally:
        # In either old ordering the first copy could already have committed.
        sessions = {session_id for session_id, _ in dispatches} | {call.args[2] for call in write.call_args_list}
        for session_id in sessions:
            assert storage.list_runs(session_id) == []
            assert storage.load_session(session_id) is None
    assert failure.value.kind == "refused"
    [(_, writes_before_dispatch)] = dispatches
    assert writes_before_dispatch == 0
    assert write.call_count == (0 if lost_fence else 2)
    assert stack.jobs.retained_jobs() == retained
    assert len(model.requests) == 2


@pytest.mark.asyncio
async def test_nested_fork_rejects_pruning_in_the_branch_copy(stack: WorkflowStack) -> None:
    """The original result still exists, but the immediate source no longer replays it in full."""
    sentinel = "invented-violet-9105"
    stack.counting_tool.answers.append(sentinel)
    call = tool_call("answer", "original-call")
    model = stack.child_script(calls(call), answer("Done investigating"), answer("branch answer"))
    await stack.result("@0", "session", {"name": "root"})
    await stack.result("@1", "turn", ask("@0", 1, "Investigate"))
    await stack.result("@2", "session", fork("@0", 1, "branch"))
    await stack.result("@3", "turn", ask("@2", 1, "branch question"))
    assert_tool_history(model.requests[-1], call, sentinel, "branch question")
    await stack.result("@4", "session", fork("@2", 1, "registered-before-prune"))
    child = delegation_child(stack.node_job("@3"))
    storage = open_child_storage(stack.context.config, stack.context.runtime_paths, child_execution_identity(child))
    session = storage.load_session(child.session_id)
    assert session is not None
    inherited = next(message for message in session.runs[0].messages if message.role == "tool")
    assert inherited.content == sentinel
    assert update_pruned_tool_outputs(storage, session=session, add_ids=[inherited.id])

    with pytest.raises(NodeFailed, match="exact session history is unavailable"):
        await stack.result("@5", "session", fork("@2", 1, "registered-after-prune"))
    with pytest.raises(NodeFailed, match="exact session history is unavailable"):
        await stack.result("@6", "turn", ask("@4", 1, "extend nested branch"))
    # This was a branch-local prune: the original can still be forked.
    await stack.result("@7", "session", fork("@0", 1, "other"))
    assert len(model.requests) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("spent", ["empty", "recovered-tool", "missing"])
async def test_fork_after_restart_keeps_only_verified_replay_history(stack: WorkflowStack, spent: str) -> None:
    """Restart accounting can include an empty checkpoint; a recovered tool exchange still belongs to the cut."""
    stack.continues = lambda job: job.kind == "delegation"
    blocked = asyncio.Event()
    after_tool = spent == "recovered-tool"
    tool_steps = [calls(tool_call("answer", "branch-evidence"))] if after_tool else []
    stack.counting_tool.answers.append("invented-mint-5162")
    model = stack.child_script(
        answer("source finding"),
        *tool_steps,
        [Await(blocked.wait), *answer("not reached")],
    )
    prefix = (
        ("@0", "session", {"name": "source"}),
        ("@1", "turn", ask("@0", 1, "Investigate")),
        ("@2", "session", fork("@0", 1, "branch")),
    )
    for key, kind, args in prefix:
        await stack.result(key, kind, args)
    branch_ask = ask("@2", 1, "Extend the finding")
    await stack.submit("@3", "turn", branch_ask)
    await stack.until(lambda: len(model.requests) == (3 if after_tool else 2))
    old_child = delegation_child(stack.node_job("@3"))
    spent_run_id = old_child.run_id

    await stack.restart()
    continued = stack.child_script(answer("branch finding"), answer("follow-up"), answer("nested"))
    await stack.continue_agents()
    await stack.until(lambda: stack.node_job("@3").status == "completed")
    assert stack.node_job("@3").adapter[SPENT_RUNS_KEY] == [spent_run_id]
    storage = open_child_storage(stack.context.config, stack.context.runtime_paths, child_execution_identity(old_child))
    checkpoint = storage.get_run(spent_run_id)
    assert checkpoint is not None
    assert checkpoint.status is (RunStatus.completed if after_tool else RunStatus.error)
    if spent == "missing":
        with storage.transaction(write=True, session_id=old_child.session_id) as conn:
            deleted = delete_runs_in_transaction(conn, storage.names, [spent_run_id], session_id=old_child.session_id)
            assert deleted == {spent_run_id}

    assert await stack.recover() == [stack.run_id]
    for key, kind, args in prefix:
        assert (await stack.submit(key, kind, args)).cached
    assert await stack.result("@3", "turn", branch_ask) == "branch finding"
    followup = ask("@2", 2, "Follow up")
    if spent == "missing":
        with pytest.raises(NodeFailed, match="exact session history is unavailable"):
            await stack.result("@4", "turn", followup)
        assert len(continued.requests) == 1
        return

    assert await stack.result("@4", "turn", followup) == "follow-up"
    await stack.result("@5", "session", fork("@2", 2, "nested"))
    assert await stack.result("@6", "turn", ask("@5", 1, "Check both findings")) == "nested"
    history = continued.requests[-1].messages
    assert [m.content for m in history if m.role == "assistant" and not m.tool_calls] == [
        "source finding",
        "branch finding",
        "follow-up",
    ]
    assert [(m.tool_call_id, m.content) for m in history if m.role == "tool"] == (
        [("branch-evidence", "invented-mint-5162")] if after_tool else []
    )
    assert stack.counting_tool.calls == int(after_tool)


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", ["ordinary", "unchanged", "edited", "explicit"])
async def test_failed_turn_retry_only_reuses_a_fork_child_for_the_same_work(stack: WorkflowStack, retry: str) -> None:
    """Edited and explicit fork retries discard failed-turn history; normal continuation still reuses its child."""

    class EvidenceTools(Toolkit):
        name = "evidence"

        @tool(read_only=True)
        def read_evidence(self, fact: str) -> str:
            """Read the evidence for this inquiry."""
            return fact

    with registered_toolkit("evidence", EvidenceTools, function_names=("read_evidence",)):
        stack.context.config.agents[stack.context.agent_name].tools.append(ToolConfigEntry(name="evidence"))
        session = "@0" if retry == "ordinary" else "@2"
        prefix = [("@0", "session", {"name": "root"})]
        inherited = []
        if session == "@2":
            prefix += [("@1", "turn", ask("@0", 1, "Read the source")), ("@2", "session", fork("@0", 1, "branch"))]
            inherited = [calls(tool_call("read_evidence", "source", fact="inherited fact")), answer("Parent answer")]
        prefix.append(("@3", "turn", ask(session, 1, "Start investigating")))
        stale = tool_call("read_evidence", "earlier-read", fact="stale fact")
        stack.child_script(
            *inherited,
            answer("First answer"),
            calls(stale),
            *(answer("not JSON") for _ in range(SCHEMA_TURNS)),
        )
        second = ask(session, 2, "Is the old finding confirmed?") | {"schema": {"type": "boolean"}}
        for key, kind, args in prefix:
            await stack.result(key, kind, args)
        with pytest.raises(NodeFailed) as failure:
            await stack.result("@4", "turn", second)
        assert failure.value.kind == "schema"
        failed = _node(stack, "@4")
        assert not failed.links.get("made")
        old = delegation_child(stack.node_job("@4"))
        if retry == "unchanged":
            storage = open_child_storage(
                stack.context.config,
                stack.context.runtime_paths,
                child_execution_identity(old),
            )
            child_session = storage.load_session(old.session_id)
            assert child_session is not None
            original = next(msg.id for msg in child_session.runs[0].messages if msg.role == "tool")
            assert update_pruned_tool_outputs(storage, session=child_session, add_ids=[original])

        await stack.end_attempt(ScriptRunState.FAILED)
        await stack.resume(
            stack.run_id,
            **({"source": "def main(args): return 2"} if retry == "edited" else {}),
            rerun=[f"n{failed.seq}"] if retry == "explicit" else [],
        )
        for key, kind, args in prefix:
            assert (await stack.submit(key, kind, args)).cached
        model = stack.child_script(answer("true"), answer("Nested answer"))
        revised = second | {"message": "Is the new finding confirmed?"} if retry == "edited" else second
        assert await stack.result("@4", "turn", revised) is True
        assert _node(stack, "@4").generation > failed.generation
        same_child = delegation_child(stack.node_job("@4")).session_id == old.session_id
        tools = [m.content for m in model.requests[0].messages if m.role == "tool"]
        if retry in {"ordinary", "unchanged"}:
            assert same_child
            assert "stale fact" in tools
            with pytest.raises(NodeFailed, match="exact session history is unavailable"):
                await stack.result("@5", "session", fork(session, 2, "nested"))
            return

        assert tools == ["inherited fact"]
        assert not same_child
        await stack.result("@5", "session", fork(session, 2, "nested"))
        assert await stack.result("@6", "turn", ask("@5", 1, "Check our work")) == "Nested answer"
        expected = ["Parent answer", "First answer"]
        for request, assistants in zip(model.requests, (expected, [*expected, "true"]), strict=True):
            assert [m.content for m in request.messages if m.role == "tool"] == ["inherited fact"]
            assert [m.content for m in request.messages if m.role == "assistant" and m.content] == assistants
            if retry == "edited":
                assert not any("Is the old finding confirmed?" in msg for msg in _users(request))


@pytest.mark.asyncio
async def test_cut_survives_restart_and_changed_branch_turn_with_corrections(stack: WorkflowStack) -> None:
    """The cut and schema repair survive a restart; a changed branch turn gets a fresh exact prefix."""
    parent_turn = ask("@0", 1, "parent question") | {"schema": {"type": "boolean"}}
    stack.child_script(answer("invalid answer"), answer("true"), answer("first response"), answer("discard me"))
    await stack.result("@0", "session", {"name": "root"})
    assert await stack.result("@1", "turn", parent_turn) is True
    await stack.result("@2", "session", fork("@0", 1, "branch"))
    await stack.restart(kill=True)
    assert await stack.recover() == [stack.run_id]
    prefix = (
        ("@0", "session", {"name": "root"}),
        ("@1", "turn", parent_turn),
        ("@2", "session", fork("@0", 1, "branch")),
    )
    branch_turn = ask("@2", 1, "branch question")
    for key, kind, args in prefix:
        assert (await stack.submit(key, kind, args)).cached
    source = delegation_child(stack.node_job("@1"))
    await stack.result("@3", "turn", branch_turn)
    first = delegation_child(stack.node_job("@3"))
    await stack.result("@4", "turn", ask("@2", 2, "discarded question"))
    old = delegation_child(stack.node_job("@4"))
    await stack.finish_attempt("first attempt")
    await stack.restart()
    await stack.resume(stack.run_id, source="def main(args): return 2")
    model = stack.child_script(answer("new response"), answer("nested response"))
    for key, kind, args in (*prefix, ("@3", "turn", branch_turn)):
        assert (await stack.submit(key, kind, args)).cached
    await stack.result("@4", "turn", ask("@2", 2, "changed question"))
    assert delegation_child(stack.node_job("@4")).session_id != old.session_id
    await stack.result("@5", "session", fork("@2", 2, "nested"))
    await stack.result("@6", "turn", ask("@5", 1, "nested question"))
    for request in model.requests:
        users = "\n".join(_users(request))
        assert all(
            piece in users
            for piece in ("parent question", "Your answer did not match", "branch question", "changed question")
        )
        assert "discarded question" not in users
        assert [m.content for m in request.messages if m.role == "assistant"][:3] == [
            "invalid answer",
            "true",
            "first response",
        ]
    for outdated in (source, first):
        storage = open_child_storage(
            stack.context.config,
            stack.context.runtime_paths,
            child_execution_identity(outdated),
        )
        inherited = storage.list_runs(outdated.session_id)[0].run_id
        with storage.transaction(write=True, session_id=outdated.session_id) as conn:
            assert delete_runs_in_transaction(
                conn,
                storage.names,
                [inherited],
                session_id=outdated.session_id,
            )
    await stack.finish_attempt("rebuilt attempt")
    await stack.resume(stack.run_id, rerun=["n4"])
    model = stack.child_script(answer("new first response"), answer("continued response"))
    for key, kind, args in prefix:
        assert (await stack.submit(key, kind, args)).cached
    assert await stack.result("@3", "turn", ask("@2", 1, "Rewritten first question")) == "new first response"
    assert [m.content for m in model.requests[-1].messages if m.role == "assistant"] == ["invalid answer", "true"]
    assert await stack.result("@4", "turn", ask("@2", 2, "Continue new first answer")) == "continued response"
    assert [m.content for m in model.requests[-1].messages if m.role == "assistant"] == [
        "invalid answer",
        "true",
        "new first response",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("disruption", ["deleted-earlier-child", "pruned-owned-seed", "initially-empty"])
async def test_rebuilt_fork_uses_the_owned_prefix_after_replaying_an_earlier_ask(
    stack: WorkflowStack,
    disruption: str,
) -> None:
    """A replayed ask proves the copied turn in the current seed, not the superseded child's rows."""
    empty = disruption == "initially-empty"
    prior = [] if empty else [("@1", "turn", ask("@0", 1, "Investigate"))]
    inherited = [] if empty else [calls(tool_call("answer", "original-call")), answer("Done investigating")]
    stack.child_script(*inherited, answer("invalid"), answer("true"), answer("old second answer"))
    first_ask = ask("@2", 1, "First branch question") | {"schema": {"type": "boolean"}}
    prefix = [
        ("@0", "session", {"name": "root"}),
        *prior,
        ("@2", "session", fork("@0", int(not empty), "branch")),
        ("@3", "turn", first_ask),
    ]
    for key, kind, args in prefix:
        await stack.result(key, kind, args)
    earlier = delegation_child(stack.node_job("@3"))
    await stack.result("@4", "turn", ask("@2", 2, "Old second question"))

    await stack.finish_attempt("first attempt")
    await stack.resume(stack.run_id, source="def main(args): return 2")
    stack.child_script(answer("rebuilt second answer"))
    for key, kind, args in prefix:
        assert (await stack.submit(key, kind, args)).cached
    await stack.result("@4", "turn", ask("@2", 2, "Rebuilt second question"))
    owned = delegation_child(stack.node_job("@4"))
    assert owned.session_id != earlier.session_id

    affected = owned if disruption == "pruned-owned-seed" else earlier
    storage = open_child_storage(stack.context.config, stack.context.runtime_paths, child_execution_identity(affected))
    session = storage.load_session(affected.session_id)
    assert session is not None
    if affected == owned:
        tool = next(message for message in session.runs[0].messages if message.role == "tool")
        assert update_pruned_tool_outputs(storage, session=session, add_ids=[tool.id])
    else:
        with storage.transaction(write=True, session_id=affected.session_id) as conn:
            assert delete_runs_in_transaction(
                conn,
                storage.names,
                [run.run_id for run in session.runs],
                session_id=affected.session_id,
            )

    await stack.finish_attempt("rebuilt attempt")
    await stack.resume(stack.run_id, source="def main(args): return 3")
    model = stack.child_script(answer("new answer"))
    for key, kind, args in prefix:
        assert (await stack.submit(key, kind, args)).cached
    nest = fork("@2", 1, "nested")
    second_ask = ask("@2", 2, "New second question")
    if disruption == "pruned-owned-seed":
        with pytest.raises(NodeFailed, match="exact session history is unavailable"):
            await stack.result("@5", "session", nest)
        with pytest.raises(NodeFailed, match="exact session history is unavailable"):
            await stack.result("@4", "turn", second_ask)
        assert not model.requests
        return
    if empty:
        await stack.result("@5", "session", nest)
        assert await stack.result("@6", "turn", ask("@5", 1, "Check first answer")) == "new answer"
    else:
        assert await stack.result("@4", "turn", second_ask) == "new answer"
    assert [m.content for m in model.requests[-1].messages if m.role == "assistant" and m.content] == (
        (["Done investigating"] if not empty else []) + ["invalid", "true"]
    )


@pytest.mark.asyncio
async def test_fork_lineage_changes_for_new_parent_generation_but_not_later_turns(stack: WorkflowStack) -> None:
    """An unchanged wire call cannot reuse a cut made from a different source generation."""

    async def register_and_ask_parent(later: str) -> bool:
        await stack.result("@0", "session", {"name": "root"})
        await stack.result("@1", "turn", ask("@0", 1, "the source"))
        registered = await stack.submit("@2", "session", fork("@0", 1, "branch"))
        await stack.result("@3", "turn", ask("@0", 2, later))
        return registered.cached

    stack.child_script(answer("first finding"), answer("later"), answer("first branch answer"))
    assert not await register_and_ask_parent("old later question")
    await stack.result("@4", "turn", ask("@2", 1, "branch question"))
    await stack.finish_attempt("round one")
    await stack.resume(stack.run_id, source="def main(args): return 2")
    with pytest.raises(NodeFailed, match="unknown or stale session"):
        await stack.result("@6", "session", fork("@0", 0, "not a current source"))
    with pytest.raises(WorkflowRunStoreError, match="registered in the current workflow attempt"):
        await stack.result("@7", "turn", ask("@2", 1, "not a current branch"))
    stack.child_script(answer("new later"))
    assert await register_and_ask_parent("changed later question")
    assert _node(stack, "@2").generation == 1
    saved = _node(stack, "@2")
    await stack.finish_attempt("round two")
    await stack.resume(stack.run_id, rerun=["n2"])
    model = stack.child_script(answer("second finding"), answer("parent only"), answer("branch answer"))
    assert not await register_and_ask_parent("changed later question")
    updated = _node(stack, "@2")
    assert (updated.generation, updated.wire_digest) == (2, saved.wire_digest)
    assert updated.digest != saved.digest
    await stack.result("@4", "turn", ask("@2", 1, "branch question"))
    history = [m.content for m in model.requests[-1].messages if m.role == "assistant"]
    assert history == ["second finding"]


@pytest.mark.asyncio
async def test_fork_preserves_run_boundaries_for_history_limits(stack: WorkflowStack) -> None:
    """The latest-run window keeps the parent's correction, not its whole flattened transcript."""
    stack.context.config.defaults.num_history_runs = 1
    model = stack.child_script(answer("unparseable"), answer("true"), answer("branch answer"))
    await stack.result("@0", "session", {"name": "root"})
    assert await stack.result("@1", "turn", ask("@0", 1, "original question") | {"schema": {"type": "boolean"}})
    await stack.result("@2", "session", fork("@0", 1, "branch"))
    await stack.result("@3", "turn", ask("@2", 1, "branch question"))
    users = "\n".join(_users(model.requests[-1]))
    assert "Your answer did not match" in users
    assert "original question" not in users
    assert [m.content for m in model.requests[-1].messages if m.role == "assistant"] == ["true"]


def test_sdk_fork_uses_its_own_registration_and_turn_counter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fork sends only its source and cut, and its own first turn starts at one."""
    with FakeWorkflowGateway(tmp_path / "capability") as gateway:
        sdk_env(monkeypatch, gateway)
        monkeypatch.setattr(sdk._local, "lane", sdk._Lane(""), raising=False)
        gateway.respond = lambda _request: completed("ok")
        parent = sdk.spawn("researcher", model="fast", output_path="parent.txt")
        parent.ask("investigate")
        a = parent.fork()
        b = a.fork("review")
        parent.ask("parent only")
        sdk.parallel([lambda: a.ask("A"), lambda: b.ask("B")])
    registrations = [(node["key"], node["args"]) for node in gateway.nodes if node["kind"] == "session"]
    assert registrations[1:] == [
        ("@2", {"fork": "@0", "turn": 1, "name": "researcher-fork-@2"}),
        ("@3", {"fork": "@2", "turn": 0, "name": "review"}),
    ]
    asks = [(node["args"]["session"], node["args"]["turn"]) for node in gateway.nodes if node["kind"] == "turn"]
    assert sorted(asks) == [("@0", 1), ("@0", 2), ("@2", 1), ("@3", 1)]


@pytest.mark.asyncio
async def test_delegation_policy_sees_session_turn_prompt_and_fork_lineage(stack: WorkflowStack) -> None:
    """Registering a fork runs nothing; both turns of the fork disclose the actual task and their copied lineage."""
    seen: list[tuple[str, str, bool, str]] = []

    @hook(EVENT_DELEGATION_BEFORE_DISPATCH)
    async def inspect(ctx: DelegationBeforeDispatchContext) -> None:
        seen.append((ctx.operation, ctx.task, ctx.has_fork, ctx.grant))

    publish_hook_plugin(stack.context.config, stack.context.runtime_paths, "fork-policy", [inspect])
    stack.child_script(answer("parent"), answer("branch"), answer("follow-up"))
    await stack.result("@0", "session", {"name": "parent"})
    await stack.result("@1", "turn", ask("@0", 1, "Original question"))
    await stack.result("@2", "session", fork("@0", 1, "branch"))
    assert seen == [("start", "Original question", False, "workflow")]
    await stack.result("@3", "turn", ask("@2", 1, "Question on the fork"))
    await stack.result("@4", "turn", ask("@2", 2, "Follow-up question"))
    assert seen == [
        ("start", "Original question", False, "workflow"),
        ("start", "Question on the fork", True, "workflow"),
        ("continue", "Follow-up question", True, "workflow"),
    ]
