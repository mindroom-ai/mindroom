"""Tests for agent nodes: one `agent()` call of a workflow script as one delegation job.

Level: engine harness (`WorkflowStack`) with the real job runtime and real delegation; each agent's model is scripted.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from contextlib import suppress
from dataclasses import replace
from datetime import timedelta
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
import pytest_asyncio
from structlog.testing import capture_logs

from mindroom import loop_hooks
from mindroom.agent_cli.protocol import ToolCallOperation
from mindroom.approval import manager as approval_manager
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.delegation import lifecycle
from mindroom.delegation.background import delegation_child
from mindroom.delegation.lifecycle import running_child_run
from mindroom.delegation.recovery import read_child_evidence, read_child_run
from mindroom.delegation.state import DELEGATION_VETOED_KEY, SPENT_RUNS_KEY
from mindroom.dispatch_source import REACTIVE_TRIGGER_SOURCE_KIND, SILENT_SCHEDULE_SOURCE_KIND
from mindroom.event_journal.approval_calls import BackgroundApprovalDecision
from mindroom.live_frames import subagents as subagent_frames
from mindroom.llm.errors import ProviderError
from mindroom.llm.provider import TextDelta, TurnCompleted
from mindroom.llm.usage import Decoded
from mindroom.orchestration import workflow_runtime
from mindroom.orchestration.workflow_runtime import WorkflowRuntimeLifecycle
from mindroom.script_runs import manager as script_manager
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.script_runs.models import ScriptRunState
from mindroom.script_runs.reasons import PLUGIN_TOOLS_CHANGED
from mindroom.tool_jobs import control as job_control
from mindroom.tool_jobs import runtime as tool_job_runtime
from mindroom.tool_jobs.client_cancel import conversation_jobs
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.publication import _jobs_state_content
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, TurnRestrictions, default_capability_denial_message
from mindroom.workflow_runs import agent_nodes, peers
from mindroom.workflow_runs import engine as engine_module
from mindroom.workflow_runs import nodes as nodes_module
from mindroom.workflow_runs.agent_nodes import works as agent_nodes_works
from mindroom.workflow_runs.graph import graph_rows
from mindroom.workflow_runs.models import DispatchHandle, WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.store import SupersededAttemptError
from mindroom.workflow_runs.structured import SCHEMA_TURNS
from tests.delegation_helpers import offered_tools
from tests.fakes.scripted_model import Await, answer, calls, tool_call, usage
from tests.minimal_agent_fixtures import (  # noqa: F401 - agent_cli_api is a pytest fixture
    agent_cli_api,
    cli_window,
    install_scripted_shell,
    settled_receipt,
    shell_cli_owner,
)
from tests.providers.golden_support import pipeline_provider
from tests.scripted_agent_helpers import raising
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_mocks import install_model_providers
from tests.tool_job_helpers import JobApprovalCards, wait_for_status
from tests.workflow_helpers import NodeFailed, WorkflowStack, maintenance_deadline, set_run, tool_args, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping
    from pathlib import Path
    from typing import Literal

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.recovery import ChildToolEvidence
    from mindroom.delegation.state import DelegationChild
    from mindroom.llm.runs import RunRecord
    from mindroom.tool_jobs.runtime import BackgroundJob, BackgroundOutcome, JobGrant
    from mindroom.workflow_runs.models import WorkflowNode, WorkflowRun

_PROMPT: dict[str, object] = {"prompt": "Say hi"}


@pytest_asyncio.fixture
async def stack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workflow_database: ResolvedStoreDatabase,
) -> AsyncIterator[WorkflowStack]:
    """The harness with the real job runtime, scripted agents and one started run; no tool asks for approval."""
    monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
    monkeypatch.setattr(agent_nodes, "RECHECK_SECONDS", 0.05)
    with workflow_stack(tmp_path, database=workflow_database, extra_tools=("workflow",), require_approval=()) as stack:
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()
        yield stack
        await stack.close()


@pytest.mark.asyncio
async def test_agent_node_runs_a_child_job_and_saves_the_raw_answer_and_usage(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The node's result is what the child wrote, with no receipt after it; its job is the run's, at the owner's depth."""
    monkeypatch.setattr(stack.jobs, "child_start_slot", MagicMock(side_effect=AssertionError("Workflow took a slot")))
    stack.child_script(answer("hi", usage(11, 3)))

    assert await stack.result("@0", "agent", {"prompt": "Say hi"}) == "hi"

    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    # The answer is saved first and the job acknowledged after it.
    await stack.until(lambda: stack.node_job("@0").consumed)
    job, child = stack.node_job("@0"), delegation_child(stack.node_job("@0"))
    assert (node.state, node.generation, node.label) == (WorkflowNodeState.COMPLETED, 1, "Say hi")
    assert (job.kind, job.depth, job.status, job.consumed) == ("delegation", 0, "completed", True)
    assert (child.workflow_run_id, child.workflow_node_key, child.workflow_generation) == (stack.run_id, "@0", 1)
    assert (child.task, child.depth, child.child_agent_name) == ("Say hi", 1, "watcher")
    ids = {"job_id": job.job_id, "delegation_id": child.delegation_id, "subagent_id": child.subagent_id}
    # With the agent and the model the call resolved to, which its arguments need not name.
    assert node.links == ids | {"agent": "watcher", "model": "default"}
    listed = json.loads(await stack.call("workflow_read", action="get", run_id=stack.run_id, nodes="all"))["nodes"]
    assert [shown["links"] for shown in listed] == [node.links]
    totals = stack.store.usage_summary(stack.run_id).totals
    assert (totals["input_tokens"], totals["output_tokens"]) == (11, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("source_kind", [None, REACTIVE_TRIGGER_SOURCE_KIND, SILENT_SCHEDULE_SOURCE_KIND])
async def test_inline_workflow_agent_inherits_silent_delivery(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    source_kind: str | None,
) -> None:
    """An inline workflow without a job inherits the caller's policy and only sends frames for visible turns."""
    silent = source_kind is not None
    stack.context = replace(stack.context, source_kind=source_kind, silent=silent)
    stack.context.config.defaults.streaming.live_frames = True
    publish = MagicMock()
    monkeypatch.setattr(subagent_frames, "publish", publish)
    stack.child_script(answer("done"))

    assert await stack.result("@0", "agent", _PROMPT) == "done"
    job = stack.node_job("@0")
    assert (job.source_kind, job.silent) == (source_kind, silent)
    assert publish.called is not silent


@pytest.mark.asyncio
@pytest.mark.parametrize("source_kind", [REACTIVE_TRIGGER_SOURCE_KIND, SILENT_SCHEDULE_SOURCE_KIND])
async def test_workflow_agent_after_restart_restores_owning_jobs_silent_delivery(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    source_kind: str,
) -> None:
    """A replayed agent call stays quiet even though the rebuilt owner context is not silent."""
    monkeypatch.setattr(script_manager, "background_script_supervision_supported", lambda: True)
    await stack.finish_attempt("setup done")
    stack.continues = lambda job: job.kind == "workflow"
    origin = replace(stack.context, source_kind=source_kind, silent=True)
    handle = json.loads(
        await stack.call("workflow_write", action="start", source="def main(args): return args", context=origin),
    )
    stack.run_id, owner_job_id = handle["run_id"], handle["job_id"]
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING)
    model = stack.child_script([Await(asyncio.Event().wait), *answer("not reached")])
    await stack.submit("@0", "agent", _PROMPT)
    await stack.until(lambda: bool(model.requests))
    before = stack.node_job("@0").job_id
    if source_kind == SILENT_SCHEDULE_SOURCE_KIND:
        # Remove the flag after quiescing, so the next process loads a job last saved by the old schema.
        store, close_journal = stack.jobs._store, stack.jobs.close_journal

        async def close_with_legacy_job() -> None:
            saved = await store.load_by_id(owner_job_id)
            assert saved is not None
            payload = json.loads(saved.job_json)
            assert payload.pop("silent") is True
            await store.save(owner_job_id, json.dumps(payload), approval_end_reason=None)
            await close_journal()

        monkeypatch.setattr(stack.jobs, "close_journal", close_with_legacy_job)

    await stack.restart()
    assert (stack.context.source_kind, stack.context.silent) == (None, False)
    restored = stack.jobs.retained_job(owner_job_id)
    assert restored is not None
    assert (restored.source_kind, restored.silent) == (source_kind, True)
    await stack.next_primary()
    assert stack.store.get_run(stack.run_id).attempt == 2
    stack.context.config.defaults.streaming.live_frames = True
    publish = MagicMock()
    monkeypatch.setattr(subagent_frames, "publish", publish)
    stack.child_script(answer("done"))

    assert await stack.result("@0", "agent", _PROMPT) == "done"
    job = stack.node_job("@0")
    assert job.job_id != before
    assert (job.source_kind, job.silent) == (source_kind, True)
    publish.assert_not_called()
    await stack.finish_attempt("done")


@pytest.mark.asyncio
@pytest.mark.parametrize("restricted", [False, True], ids=["human", "watch"])
async def test_inline_workflow_preserves_restrictions_for_tool_nodes_and_self_copies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restricted: bool,
) -> None:
    """An inline workflow keeps denials without needing a parent job; reads still work."""
    monkeypatch.setattr(script_manager, "background_script_supervision_supported", lambda: True)
    denied = [
        tool_args("triggers", "triggers_write", action="watch_pr", repo="org/repo", number=1),
        tool_args("scheduler", "scheduler", action="create", message="Check CI", delay_seconds=30, new_thread=False),
        tool_args("callback_manager", "mint_callback", label="old-task"),
    ]
    restrictions = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY})) if restricted else TurnRestrictions()
    turns: list[TurnRestrictions] = []

    async def observe() -> None:
        context = get_tool_runtime_context()
        assert context is not None
        turns.append(context.turn_restrictions)

    with workflow_stack(
        tmp_path,
        extra_tools=("workflow", "triggers", "scheduler", "callback_manager"),
        require_approval=(),
    ) as stack:
        await stack.open_jobs()
        try:
            stack.script_agents(monkeypatch)
            context = replace(stack.context, turn_restrictions=restrictions)
            async with asyncio.TaskGroup() as group:
                call = group.create_task(
                    stack.call(
                        "workflow_write",
                        action="start",
                        source="def main(args):\n    return 1\n",
                        context=context,
                        depth=1,
                    ),
                )
                await stack.until(lambda: any(run.state is WorkflowRunState.RUNNING for run in stack.store.list_runs()))
                (run,) = stack.store.list_runs()
                stack.run_id = run.run_id
                assert run.job_id is None
                assert run.turn_restrictions == stack.attempt.turn_restrictions == restrictions
                listing = await stack.result("@0", "tool", tool_args("triggers", "triggers_read", action="list"))
                assert json.loads(listing)["status"] == "ok"
                if restricted:
                    for index, args in enumerate(denied, start=1):
                        receipt = await stack.settled(await stack.submit(f"@{index}", "tool", args))
                        expected = (
                            "Ask me in a new message to change your triggers."
                            if index == 1
                            else default_capability_denial_message(AUTOMATION_WRITE_CAPABILITY)
                        )
                        assert expected in str(receipt.error or receipt.result)
                stack.child_script([Await(observe), *answer("Done")])
                assert await stack.result("@4", "agent", _PROMPT) == "Done"
                assert turns == [restrictions]
                await stack.finish_attempt("finished")
                assert "finished" in await call
        finally:
            await stack.close()


@pytest_asyncio.fixture
async def gated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """The same harness, whose operator asks for approval before `append` runs; `cards` holds the open cards."""
    monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
    with workflow_stack(tmp_path, extra_tools=("workflow",)) as stack:
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), stack.jobs.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        stack.cards = cards  # type: ignore[attr-defined]
        await stack.start()
        yield stack
        if not cards.decision.done():
            cards.decision.cancel()
        await stack.close()


def _node(stack: WorkflowStack, key: str = "@0") -> WorkflowNode:
    node = stack.store.get_node(stack.run_id, key)
    assert node is not None
    return node


def _hanging(stack: WorkflowStack, text: str = "late", agent: str = "watcher") -> asyncio.Event:
    """Script a turn that waits until the returned event is set, then answers *text*."""
    gate = asyncio.Event()
    stack.child_script([Await(gate.wait), *answer(text)], agent=agent)
    return gate


async def _replayed(stack: WorkflowStack) -> None:
    """Lose the attempt to an interruption of its process and let the pass start the next one."""
    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
    assert await stack.maintain() == [stack.run_id]


def _node_jobs(stack: WorkflowStack) -> list[BackgroundJob]:
    return [job for job in stack.jobs.retained_jobs() if job.kind == "delegation"]


@pytest.mark.asyncio
async def test_agent_node_updates_why_it_is_waiting_for_a_person(stack: WorkflowStack) -> None:
    """Closing the tool approval still leaves a secret request, which the graph shows instead."""
    finish = _hanging(stack, "done")
    await stack.submit("@0", "agent", _PROMPT)
    await stack.until(lambda: bool(_node_jobs(stack)))
    job_id = stack.node_job("@0").job_id

    def waiting_for(reason: str) -> bool:
        node = _node(stack)
        return (node.state, node.waiting_on) == (WorkflowNodeState.WAITING, reason)

    await stack.jobs.set_awaiting_approval(job_id, awaiting=True)
    await stack.until(lambda: waiting_for("approval"))
    async with stack.jobs.human_decision_wait(job_id, kind="secret"):
        await stack.jobs.set_awaiting_approval(job_id, awaiting=False)
        await stack.until(lambda: waiting_for("secret"))
        assert stack.node_job("@0").status == "awaiting_approval"
        [row] = graph_rows([_node(stack)], {}, (), ()).nodes
        assert (row["status"], row["waiting_on"]) == ("waiting", "secret")
    finish.set()
    assert await stack.result("@0", "agent", _PROMPT) == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("before_run", [False, True], ids=["provider-failure", "startup-failure"])
async def test_failed_node_reruns_on_resume_as_a_new_job(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    before_run: bool,
) -> None:
    """A turn that failed is asked again by the next attempt, as the node's next generation with a job of its own."""

    async def fail_start(*_args: object, **_kwargs: object) -> None:
        msg = "Could not start the child turn."
        raise OSError(msg)

    model = stack.child_script([raising(ProviderError("The provider is down.", provider="Synthetic"))])
    with monkeypatch.context() as startup:
        if before_run:
            startup.setattr("mindroom.delegation.execution.start_child_turn", fail_start)
        diagnostic = "Could not start the child turn" if before_run else "The provider is down"
        with pytest.raises(NodeFailed, match=diagnostic) as failed:
            await stack.result("@0", "agent", _PROMPT)
    first = stack.node_job("@0")
    record = await read_child_run(delegation_child(first), stack.context.config, stack.context.runtime_paths)
    assert (record is None) == before_run
    if before_run:
        assert not model.requests
        assert DELEGATION_VETOED_KEY not in first.adapter
        assert stack.tree_usage_entries() == [{"cost_usd": None, "cost_unknown": True, "cost_unreadable": False}]
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id)
    stack.child_script(answer("ok"))

    assert await stack.result("@0", "agent", _PROMPT) == "ok"

    assert (failed.value.kind, first.status) == ("failed", "failed")
    assert (_node(stack).generation, stack.node_job("@0").job_id != first.job_id) == (2, True)
    assert len(_node_jobs(stack)) == 2


@pytest.mark.asyncio
async def test_saved_answer_is_reused_and_no_agent_runs_again(stack: WorkflowStack) -> None:
    """A resume returns the saved answer of a completed turn, marked cached: no model is asked, and nothing is paid twice."""
    model = stack.child_script(answer("hi"))
    assert await stack.result("@0", "agent", _PROMPT) == "hi"
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id)

    receipt = await stack.submit("@0", "agent", _PROMPT, {"timeout": 5})

    assert (receipt.cached, receipt.result, len(model.requests), len(_node_jobs(stack))) == (True, "hi", 1, 1)


@pytest.mark.asyncio
async def test_agent_only_foreach_restamps_labels_without_new_turns(stack: WorkflowStack) -> None:
    """Add and remove a branch label on resume without replacing either agent or relabeling the named one."""
    model = stack.child_script(answer("first"), answer("second"))
    members: dict[str, object] = {"members": ["/0:west", "/0:east"]}
    west, east = "/0:west@0", "/0:east@0"
    named_args = _PROMPT | {"name": "reviewer"}
    named_meta: dict[str, object] = {"name": "reviewer"}
    await stack.result("@0", "group", {"op": "foreach"}, members)
    assert await stack.result(west, "agent", _PROMPT) == "first"
    assert await stack.result(east, "agent", named_args, named_meta) == "second"
    original = {key: _node(stack, key) for key in (west, east)}
    assert (original[west].label, original[east].label) == ("Say hi", "reviewer")

    for west_label in ("West", None):
        await stack.end_attempt(ScriptRunState.FAILED)
        await stack.resume(stack.run_id)
        assert (await stack.submit("@0", "group", {"op": "foreach"}, members)).cached
        west_meta: dict[str, object] = {"label": west_label} if west_label is not None else {}
        for key, args, meta, label in (
            (west, _PROMPT, west_meta, west_label or "Say hi"),
            (east, named_args, named_meta, "reviewer"),
        ):
            reused = await stack.submit(key, "agent", args, meta)
            saved, before = _node(stack, key), original[key]
            assert (reused.cached, reused.result) == (True, before.result)
            assert (saved.label, saved.name) == (label, before.name)
            assert (saved.generation, saved.handle, saved.digest) == (before.generation, before.handle, before.digest)
        assert (len(model.requests), len(_node_jobs(stack))) == (2, 2)


@pytest.mark.asyncio
async def test_redelivered_request_attaches_and_starts_one_child(stack: WorkflowStack) -> None:
    """The same call sent twice by one attempt is one node and one job, also while the turn still runs."""
    gate = _hanging(stack, "once")
    first = await stack.submit("@0", "agent", _PROMPT)

    again = await stack.submit("@0", "agent", _PROMPT)
    gate.set()

    assert (first.id, first.state) == (again.id, "running")
    assert await stack.result("@0", "agent", _PROMPT) == "once"
    assert len(_node_jobs(stack)) == 1


@pytest.mark.asyncio
async def test_next_attempt_waits_for_the_job_that_still_runs_and_starts_none(stack: WorkflowStack) -> None:
    """An agent outlives the attempt that asked for it: the replay finds its node live and takes the same answer."""
    gate = _hanging(stack, "survived")
    await stack.submit("@0", "agent", _PROMPT, {"label": "Old"})
    await _replayed(stack)

    attached = await stack.submit("@0", "agent", _PROMPT)
    gate.set()

    assert (attached.state, attached.cached) == ("running", False)
    assert await stack.result("@0", "agent", _PROMPT) == "survived"
    assert _node(stack).label == "Say hi"
    assert (_node(stack).generation, _node(stack).attempt, len(_node_jobs(stack))) == (1, 2, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("finished_before_attach", [False, True])
async def test_replayed_agent_uses_current_label_for_schema_correction(
    stack: WorkflowStack,
    finished_before_attach: bool,
) -> None:
    """A new schema-correction job must not republish a label withdrawn on resume."""
    gate = asyncio.Event()
    stack.child_script(
        [Await(gate.wait), *answer("no JSON")],
        calls(tool_call("text", "inspect", size=3), content="Checking before final JSON"),
        answer("true"),
    )
    request = _PROMPT | {"schema": {"type": "boolean"}}
    await stack.submit("@0", "agent", request, {"label": "Old"})
    await _replayed(stack)

    if finished_before_attach:
        gate.set()
        await wait_for_status(stack.jobs, stack.node_job("@0").job_id, "completed")
        with pytest.raises(ScriptRuntimeUnavailableError, match="correct"):
            await stack.submit("@0", "agent", request)
    else:
        assert (await stack.submit("@0", "agent", request)).state == "running"
        gate.set()
    assert await stack.result("@0", "agent", request) is True
    assert delegation_child(stack.node_job("@0")).task == "Say hi"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fragment", "turn"),
    [('{"ok":', 1), ('```json\n{"ok": false}\n```\nMore to come:', 1), ('{"ok":', SCHEMA_TURNS)],
    ids=["partial-json", "parseable-block", "last-turn"],
)
async def test_schema_correction_rejects_output_limited_text(stack: WorkflowStack, fragment: str, turn: int) -> None:
    """Only a later complete answer can satisfy the schema, even if a cut-off draft contains a valid block."""
    *steps, completed = answer(fragment)
    assert isinstance(completed, TurnCompleted)
    cut_off = [*steps, replace(completed, stop_reason="output_limit")]
    earlier = [answer("not JSON") for _ in range(turn - 1)]
    model = stack.child_script(*earlier, cut_off, answer('{"ok": true}'))
    request = _PROMPT | {"schema": {"type": "object", "required": ["ok"]}}

    if turn == SCHEMA_TURNS:
        with pytest.raises(NodeFailed, match="output limit cut off the answer") as failed:
            await stack.result("@0", "agent", request)
        assert failed.value.kind == "schema"
        assert f"Partial text (not a final answer):\n{fragment}" in str(failed.value)
        node = stack.store.get_node(stack.run_id, "@0")
        assert node is not None
        assert node.result is None
        assert len(model.requests) == SCHEMA_TURNS
    else:
        assert await stack.result("@0", "agent", request) == {"ok": True}
        assert len(model.requests) == 2
        assert any("output limit cut off the answer" in str(message.content) for message in model.requests[-1].messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("corrected", [True, False], ids=["corrected", "correction-fails"])
async def test_output_limited_schema_correction_keeps_settled_write(stack: WorkflowStack, corrected: bool) -> None:
    """The correction continues after a settled write, and a failed correction does not replay the write."""
    *steps, completed = answer('{"ok":')
    assert isinstance(completed, TurnCompleted)
    model = stack.child_script(
        calls(tool_call("append", "write", line="once")),
        [*steps, replace(completed, stop_reason="output_limit")],
        *([answer('{"ok": true}')] if corrected else [answer("not JSON")] * (SCHEMA_TURNS - 1)),
    )
    request = _PROMPT | {"schema": {"type": "object", "required": ["ok"]}}

    if corrected:
        assert await stack.result("@0", "agent", request) == {"ok": True}
        assert len(model.requests) == 3
    else:
        with pytest.raises(NodeFailed) as failed:
            await stack.result("@0", "agent", request)
        assert failed.value.kind == "indeterminate"
        assert len(model.requests) == SCHEMA_TURNS + 1
    assert any("output limit cut off the answer" in str(message.content) for message in model.requests[2].messages)
    assert stack.counting_tool.lines == ["once"]


@pytest.mark.asyncio
async def test_schema_correction_uses_the_model_the_child_switched_to(stack: WorkflowStack) -> None:
    """A correction keeps the preceding turn's requested model even if the original choice is revoked."""
    config = stack.context.config
    caller = config.agents[stack.context.agent_name]
    caller.tools = [*caller.tools, "thread_model"]
    caller.allowed_subagent_models = ["default", "alternate"]
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate-model")
    live = config
    stack.context = replace(stack.context, config_provider=lambda: live)

    async def reload() -> None:
        nonlocal live
        live = config.model_copy(deep=True)
        caller = live.agents[stack.context.agent_name]
        caller.default_subagent_model, caller.allowed_subagent_models = "alternate", ["alternate"]

    model = stack.child_script(
        calls(tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall")),
        [Await(reload), *answer("not JSON")],
        answer("true"),
    )
    assert await stack.result("@0", "agent", _PROMPT | {"model": "default", "schema": {"type": "boolean"}}) is True
    assert delegation_child(stack.node_job("@0")).requested_model_name == "alternate"
    assert len(model.requests) == 3
    assert "not JSON" in [m.content for m in model.requests[-1].messages if m.role == "assistant"]


@pytest.mark.asyncio
async def test_job_that_ended_between_two_attempts_is_copied_and_not_run_again(stack: WorkflowStack) -> None:
    """The answer of a turn that ended while no attempt waited for it is read from its job, and the job acknowledged."""
    gate = _hanging(stack, "meanwhile")
    await stack.submit("@0", "agent", _PROMPT)
    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
    await stack.engine.settle(stack.store.get_run(stack.run_id), replay=True)
    gate.set()
    await wait_for_status(stack.jobs, stack.node_job("@0").job_id, "completed")
    assert (_node(stack).state, stack.node_job("@0").consumed) == (WorkflowNodeState.RUNNING, False)
    assert await stack.maintain() == [stack.run_id]

    receipt = await stack.submit("@0", "agent", _PROMPT)

    assert (receipt.state, receipt.result, receipt.cached) == ("completed", "meanwhile", True)
    assert (stack.node_job("@0").consumed, len(_node_jobs(stack))) == (True, 1)


@pytest.mark.asyncio
async def test_job_that_was_never_started_ends_its_call_as_safe_to_run_again(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The node names its job before the job starts: when the start then fails, nothing ran, and the call says so."""
    start = stack.jobs.start

    async def failing_start(*_args: object, **_options: object) -> None:
        msg = "The journal is gone."
        raise OSError(msg)

    monkeypatch.setattr(stack.jobs, "start", failing_start)
    with pytest.raises(OSError, match="The journal is gone"):
        await stack.submit("@0", "agent", _PROMPT)
    monkeypatch.setattr(stack.jobs, "start", start)

    with pytest.raises(NodeFailed) as stopped:
        await stack.result("@0", "agent", _PROMPT)

    node = _node(stack)
    assert (stopped.value.kind, node.state, node.handle and node.handle.dispatched) == (
        "interrupted",
        WorkflowNodeState.FAILED,
        False,
    )
    assert "A resume runs it again" in str(stopped.value)
    assert _node_jobs(stack) == []
    assert stack.tree_usage_entries() == []
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id)
    stack.child_script(answer("second try"))
    assert await stack.result("@0", "agent", _PROMPT) == "second try"


@pytest.mark.asyncio
async def test_unstarted_correction_does_not_offer_automatic_rerun_after_an_earlier_write(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A correction that never starts doesn't make it safe to repeat the earlier turn's write."""
    start = stack.jobs.start
    stopped = asyncio.Event()

    async def interrupt_correction(job_id: str, **options: Any) -> object:  # noqa: ANN401 - forwarded job options.
        if _node(stack).links.get("turn") == 2:
            stopped.set()
            raise asyncio.CancelledError
        return await start(job_id, **options)

    monkeypatch.setattr(stack.jobs, "start", interrupt_correction)
    stack.child_script(calls(tool_call("append", "c1", line="a")), answer("no JSON here"))
    request = _PROMPT | {"schema": {"type": "boolean"}}
    await stack.submit("@0", "agent", request)
    await asyncio.wait_for(stopped.wait(), 5)
    await _replayed(stack)

    with pytest.raises(NodeFailed) as failed:
        await stack.result("@0", "agent", request)

    assert failed.value.kind == "indeterminate"
    assert "Check its effect" in str(failed.value)
    assert "A resume runs it again" not in str(failed.value)
    assert (_node(stack).generation, stack.counting_tool.lines) == (1, ["a"])


@pytest.mark.asyncio
async def test_request_cancelled_while_its_agent_starts_leaves_a_call_that_is_waited_for(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A script's request can be cut off after the job started: the job is the node's, and its answer still arrives."""
    start = stack.jobs.start

    async def started_then_cancelled(job_id: str, **options: Any) -> None:  # noqa: ANN401 - the runtime's own options.
        _, claim = await start(job_id, **options)
        await stack.jobs.release_wait(job_id, claim)
        raise asyncio.CancelledError

    monkeypatch.setattr(stack.jobs, "start", started_then_cancelled)
    stack.child_script(answer("still answered"))
    with pytest.raises(asyncio.CancelledError):
        await stack.submit("@0", "agent", _PROMPT)
    monkeypatch.setattr(stack.jobs, "start", start)

    assert await stack.result("@0", "agent", _PROMPT) == "still answered"
    assert len(_node_jobs(stack)) == 1


@pytest.mark.asyncio
async def test_outcome_that_the_node_could_not_take_is_given_back_to_its_job(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wait whose run moved on saves nothing and keeps nothing: the job's outcome is the next reader's."""

    def moved_on(*_args: object, **_options: object) -> bool:
        msg = "The run moved on."
        raise SupersededAttemptError(msg)

    monkeypatch.setattr(stack.store, "settle_node", moved_on)
    stack.child_script(answer("for the next reader"))
    await stack.submit("@0", "agent", _PROMPT)
    job_id = stack.node_job("@0").job_id
    await wait_for_status(stack.jobs, job_id, "completed")
    await stack.until(lambda: not (stack.engine._runs.get(stack.run_id) and stack.engine._runs[stack.run_id].tasks))

    waited = await stack.jobs.wait(job_id, owner=stack.context.execution_identity, depth=0)

    assert (waited.claim is not None, waited.job.consumed) == (True, False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("read", "diagnostic"),
    [
        ("sqlite", "The session store is locked."),
        ("postgres", "The session store connection failed."),
        ("identity", "Delegation session contains an outcome outside its requester identity"),
        ("missing", "The agent's turn left no record of how it ended."),
    ],
)
async def test_agent_whose_record_cannot_be_read_after_it_wrote_is_not_run_again(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    read: str,
    diagnostic: str,
) -> None:
    """Without the record of the turn nobody knows what it did: the call is indeterminate.

    A read that failed took nothing from the job, whose outcome stays the next reader's; a record that is not there
    is the job's whole outcome, which the node has taken.
    """
    errors: dict[str, type[Exception]] = {"sqlite": sqlite3.OperationalError, "identity": RuntimeError}
    if read == "postgres":
        errors[read] = pytest.importorskip("psycopg").OperationalError

    async def unreadable(*_args: object, **_options: object) -> Decoded[RunRecord | None]:
        if read in errors:
            raise errors[read](diagnostic)
        return Decoded(None)

    monkeypatch.setattr(agent_nodes, "read_child_evidence", unreadable)
    stack.context.config.models["default"].pricing = ModelPricing(input=1, output=1)
    stack.child_script(calls(tool_call("append", "c1", line="a")), answer("appended it", usage(11, 3)))

    with pytest.raises(NodeFailed) as unknown:
        await stack.result("@0", "agent", _PROMPT)

    assert diagnostic in str(unknown.value)
    assert "cause" not in (unknown.value.receipt.error or {})
    assert (unknown.value.kind, _node(stack).state, _node(stack).result) == (
        "indeterminate",
        WorkflowNodeState.INDETERMINATE,
        None,
    )
    await stack.until(lambda: not (stack.engine._runs.get(stack.run_id) and stack.engine._runs[stack.run_id].tasks))
    waited = await stack.jobs.wait(stack.node_job("@0").job_id, owner=stack.context.execution_identity, depth=0)
    assert (waited.claim is not None, waited.job.consumed) == (True, read == "missing")
    await stack.jobs.release_wait(waited.job.job_id, waited.claim)
    unknown_spend = [{"cost_usd": 0.000014, "cost_unknown": True, "cost_unreadable": True, "provider_calls": []}]
    if read == "identity":
        # A snapshot cannot stand in for a record that failed its identity check.
        unknown_spend = [{"cost_usd": None, "cost_unknown": True, "cost_unreadable": True}]
    assert stack.tree_usage_entries() == unknown_spend
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id)
    again = await stack.submit("@0", "agent", _PROMPT)
    assert (again.state, _node(stack).generation, stack.counting_tool.lines) == ("failed", 1, ["a"])
    assert stack.tree_usage_entries() == unknown_spend


@pytest.mark.asyncio
@pytest.mark.parametrize("valid", [False, True], ids=["schema-exhausted", "valid-answer"])
async def test_continued_agent_with_missing_spent_run_is_not_safe_to_replay(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    valid: bool,
) -> None:
    """Only a valid answer settles a continued node whose earlier turn's effects cannot be read."""
    stack.continues = lambda job: job.kind == "delegation"
    request = _PROMPT | {"schema": {"type": "boolean"}}
    first = stack.child_script(
        calls(tool_call("append", "c1", line="a")),
        [Await(asyncio.Event().wait), *answer("never")],
    )
    await stack.submit("@0", "agent", request)
    await stack.until(lambda: len(first.requests) == 2)
    before = stack.node_job("@0")
    spent = delegation_child(before).run_id
    await stack.restart()
    continued = stack.child_script(*(answer("true" if valid else "no JSON") for _ in range(SCHEMA_TURNS)))

    async def read(
        turn: DelegationChild,
        config: Config,
        paths: RuntimePaths,
        *,
        tool_evidence: ChildToolEvidence | None = None,
    ) -> Decoded[RunRecord | None]:
        if turn.run_id == spent:
            return Decoded(None)
        return await read_child_evidence(turn, config, paths, tool_evidence=tool_evidence)

    monkeypatch.setattr(agent_nodes, "read_child_evidence", read)
    await stack.continue_agents()
    (job,) = _node_jobs(stack)
    assert (job.job_id, job.adapter[SPENT_RUNS_KEY]) == (before.job_id, [spent])
    assert await stack.recover() == [stack.run_id]
    unknown_spent = {"cost_usd": None, "cost_unknown": True, "cost_unreadable": True, "mutation_unknown": True}
    if valid:
        assert await stack.result("@0", "agent", request) is True
        assert _node(stack).state is WorkflowNodeState.COMPLETED
        assert unknown_spent in stack.tree_usage_entries()
        return

    with pytest.raises(NodeFailed) as failed:
        await stack.result("@0", "agent", request)
    assert (failed.value.kind, _node(stack).state, len(continued.requests)) == (
        "indeterminate",
        WorkflowNodeState.INDETERMINATE,
        SCHEMA_TURNS,
    )
    assert unknown_spent in stack.tree_usage_entries()
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id)
    again = await stack.submit("@0", "agent", request)
    assert (again.state, _node(stack).generation, stack.counting_tool.lines) == ("failed", 1, ["a"])


@pytest.mark.asyncio
async def test_veto_before_a_workflow_child_starts_records_no_spend(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed job can prove its child executed nothing when the pre-delegation hook vetoed it."""

    async def veto(*, before: bool, **_kwargs: object) -> str | None:
        return "Blocked by policy" if before else None

    monkeypatch.setattr("mindroom.delegation.hooks.dispatch_external_tool_hooks", veto)
    model = stack.child_script(answer("Unexpected execution"))
    with pytest.raises(NodeFailed, match="Blocked by policy"):
        await stack.result("@0", "agent", _PROMPT)
    assert not model.requests
    assert not stack.tree_usage_entries()


@pytest.mark.asyncio
async def test_job_that_was_started_and_is_gone_leaves_its_call_indeterminate(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job that started and that the job runtime no longer holds may have done anything: it is not run again."""
    _hanging(stack)
    await stack.submit("@0", "agent", _PROMPT)
    assert _node(stack).handle == DispatchHandle("job", stack.node_job("@0").job_id, dispatched=True)
    await _replayed(stack)
    monkeypatch.setattr(stack.jobs, "retained_job", lambda _job_id: None)

    receipt = await stack.submit("@0", "agent", _PROMPT)

    assert (receipt.state, receipt.error and receipt.error["kind"]) == ("failed", "indeterminate")
    assert receipt.error is not None
    assert "cause" not in receipt.error
    assert "job record is no longer retained" in str(receipt.error["message"])
    assert "A resume runs it again" not in str(receipt.error["message"])
    assert (_node(stack).state, _node(stack).generation) == (WorkflowNodeState.INDETERMINATE, 1)
    assert stack.tree_usage_entries() == [{"cost_usd": None, "cost_unknown": True, "cost_unreadable": True}]


@pytest.mark.asyncio
async def test_edited_prompt_at_the_same_key_starts_a_new_job_and_stops_the_old_one(stack: WorkflowStack) -> None:
    """A call that changed replaces its node: the job of the old generation is cancelled, and its late end changes nothing."""
    gate = _hanging(stack, "old answer")
    old_model = stack.models["watcher"]
    await stack.submit("@0", "agent", {"prompt": "old"})
    old = stack.node_job("@0").job_id
    await stack.until(lambda: bool(old_model.requests))
    await _replayed(stack)

    # Nothing waits for the old job under the run's lock: the call is asked again, as the script's SDK does.
    with pytest.raises(ScriptRuntimeUnavailableError, match="is stopping"):
        await stack.submit("@0", "agent", {"prompt": "new"})
    assert not stack.engine.condition(stack.run_id).locked()
    await wait_for_status(stack.jobs, old, "cancelled")
    stack.child_script(answer("new answer"))
    assert await stack.result("@0", "agent", {"prompt": "new"}) == "new answer"
    gate.set()

    node = _node(stack)
    assert (node.generation, node.result, stack.node_job("@0").job_id != old) == (2, "new answer", True)


@pytest.mark.asyncio
async def test_cancelled_run_stops_its_agents_and_a_resume_runs_them_again(stack: WorkflowStack) -> None:
    """A run that ended has no live work: its agent's job is cancelled with it, and the node with the job."""
    _hanging(stack)
    await stack.submit("@0", "agent", _PROMPT)
    job_id = stack.node_job("@0").job_id

    await stack.engine.cancel(stack.run_id, reason="Stopped.")
    await wait_for_status(stack.jobs, job_id, "cancelled")

    node = _node(stack)
    assert (node.state, node.error and node.error["kind"]) == (WorkflowNodeState.CANCELLED, "cancelled")
    await stack.resume(stack.run_id)
    stack.child_script(answer("again"))
    assert await stack.result("@0", "agent", _PROMPT) == "again"
    assert _node(stack).generation == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped_in", ["its next request", "the call itself"])
async def test_a_stopped_agent_that_made_a_call_is_not_run_again_without_rerun(
    stack: WorkflowStack,
    stopped_in: str,
) -> None:
    """A Stop waits for the agent's job to end and reads what its turn did: a turn that called a tool may have written.

    The agent appended its line, or was still inside the call that appends it, when the run was stopped. A resume
    raises for its node until `rerun` names it, as it does for a tool call whose end nobody saw.
    """
    wrote, gate = asyncio.Event(), asyncio.Event()

    async def held() -> None:
        wrote.set()
        await gate.wait()

    if stopped_in == "the call itself":
        stack.counting_tool.after_effect = held
    stack.child_script(calls(tool_call("append", "c1", line="a")), [Await(held), *answer("done")])
    await stack.submit("@0", "agent", _PROMPT, {"label": "Old"})
    await asyncio.wait_for(wrote.wait(), 5)

    await stack.engine.cancel(stack.run_id, reason="Stopped.")

    node = _node(stack)
    assert (node.state, node.error and node.error["kind"]) == (WorkflowNodeState.INDETERMINATE, "indeterminate")
    assert "cause" not in (node.error or {})
    assert stack.node_job("@0").status == "cancelled"
    stack.counting_tool.after_effect = None
    await stack.resume(stack.run_id)
    stack.child_script(calls(tool_call("append", "c2", line="a")), answer("again"))
    with pytest.raises(NodeFailed) as refused:
        await stack.result("@0", "agent", _PROMPT, {"label": "New"})
    assert (refused.value.kind, stack.counting_tool.lines, _node(stack).generation) == ("indeterminate", ["a"], 1)
    assert _node(stack).label == "Old"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("wrote", "payload_missing"),
    [(True, False), (False, False), (False, True)],
    ids=["unsafe-replay", "safe-replay", "missing-payload"],
)
async def test_agent_that_failed_after_it_called_a_tool_is_not_run_again_without_rerun(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    wrote: bool,
    payload_missing: bool,
) -> None:
    """A provider error after the agent's write leaves the write made: only an agent that had called no tool reruns.

    The reproducer of the second full review (Astra B5).
    """
    suffix = "The provider aborted synthesis."
    diagnostic = "The request failed. " + "Synthetic detail. " * 30 + suffix
    lost = [raising(ProviderError(diagnostic, provider="Synthetic"))]
    stack.child_script(*([calls(tool_call("append", "c1", line="sent"))] if wrote else []), lost)
    if payload_missing:
        monkeypatch.setattr(
            stack.jobs,
            "read_payload",
            AsyncMock(side_effect=tool_job_runtime.JobUnavailableError("Result expired.")),
        )
    with pytest.raises(NodeFailed) as failed:
        await stack.result("@0", "agent", _PROMPT)
    job = stack.node_job("@0")
    assert (job.status, job.summary_truncated) == ("failed", True)
    assert suffix not in (job.result or "")
    assert failed.value.kind == ("indeterminate" if wrote else "failed")
    assert diagnostic in str(failed.value)
    assert "cause" not in (failed.value.receipt.error or {})

    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id)
    stack.child_script(calls(tool_call("append", "c2", line="sent")), answer("Recorded."))
    with suppress(NodeFailed):
        await stack.result("@0", "agent", _PROMPT)

    assert (stack.counting_tool.lines, _node(stack).generation) == (["sent"], 1 if wrote else 2)


@pytest.mark.asyncio
async def test_restart_diagnostic_does_not_offer_continuation_after_a_write(stack: WorkflowStack) -> None:
    """A job that cannot continue after restart must not offer the delegation's automatic continuation advice."""
    waiting = asyncio.Event()

    async def wait_after_write() -> None:
        waiting.set()
        await asyncio.Event().wait()

    stack.child_script(calls(tool_call("append", "c1", line="a")), [Await(wait_after_write), *answer("done")])
    await stack.submit("@0", "agent", _PROMPT)
    await asyncio.wait_for(waiting.wait(), 5)
    await stack.restart()
    await stack.continue_agents(joined=False)
    assert await stack.recover() == [stack.run_id]

    with pytest.raises(NodeFailed) as stopped:
        await stack.result("@0", "agent", _PROMPT)

    assert stopped.value.kind == "indeterminate"
    assert "was interrupted by a runtime restart or shutdown" in str(stopped.value)
    assert "continue it automatically" not in str(stopped.value)
    assert "cause" not in (stopped.value.receipt.error or {})
    assert (_node(stack).generation, stack.counting_tool.lines) == (1, ["a"])


@pytest.mark.asyncio
async def test_agent_that_timed_out_after_it_called_a_tool_is_not_run_again_without_rerun(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its time ran out after its write: the node is not `timeout`, which a resume would run again.

    The reproducer of the second full review (Opus M1b).
    """
    post_write = asyncio.Event()
    await_child = agent_nodes.await_child

    async def hang_after_write() -> None:
        post_write.set()
        await asyncio.Event().wait()

    async def await_child_after_write(*args: Any, **kwargs: Any) -> object:  # noqa: ANN401
        await asyncio.wait_for(post_write.wait(), SETTLE_TIMEOUT_SECONDS)
        return await await_child(*args, **kwargs)

    partial_text = "The write succeeded. " + "Here is a detail. " * 30 + "I was about to explain"
    stack.child_script(calls(tool_call("append", "c1", line="a")), [TextDelta(partial_text), Await(hang_after_write)])
    with monkeypatch.context() as patch:
        # Keep startup off the wall-clock budget; the real job wait still uses the event loop's clock.
        patch.setattr(agent_nodes, "time", SimpleNamespace(time=lambda: 1_000_000.0))
        patch.setattr(agent_nodes, "await_child", await_child_after_write)
        with pytest.raises(NodeFailed) as failed:
            await asyncio.wait_for(stack.result("@0", "agent", _PROMPT, {"timeout": 0.05}), SETTLE_TIMEOUT_SECONDS)
    assert (failed.value.kind, stack.counting_tool.lines) == ("indeterminate", ["a"])
    node = _node(stack)
    assert node.state is WorkflowNodeState.INDETERMINATE
    assert node.error is not None
    message = str(node.error["message"])
    assert message.startswith(f"{agent_nodes._TIMED_OUT}\n\nPartial text (not a final answer):\n{partial_text}\n\n")
    assert message.count("Partial text (not a final answer):") == 1
    assert "Delegation cancelled." not in message
    assert node.error["cause"] == "timeout"
    job = stack.node_job("@0")
    assert (job.status, job.summary_truncated) == ("cancelled", True)

    await stack.engine.cancel(stack.run_id, reason="Stopped.")
    await stack.resume(stack.run_id)
    stack.child_script(calls(tool_call("append", "c2", line="a")), answer("again"))
    with pytest.raises(NodeFailed) as replayed:
        await stack.result("@0", "agent", _PROMPT, {"timeout": 30.0})

    assert replayed.value.receipt.error == node.error
    assert stack.counting_tool.lines == ["a"]


@pytest.mark.asyncio
async def test_a_stop_does_not_wait_forever_for_an_agent_that_does_not_end(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run ends after a bounded wait, and the node of a turn nobody could read is not one to run again."""
    monkeypatch.setattr(engine_module, "_STOP_SECONDS", 0.1)
    _hanging(stack)
    await stack.submit("@0", "agent", _PROMPT)
    job_id = stack.node_job("@0").job_id
    asked: list[str] = []

    async def ignored(job_id: str, **_options: object) -> None:
        asked.append(job_id)

    monkeypatch.setattr(stack.jobs, "request_cancel", ignored)

    ended = await asyncio.wait_for(stack.engine.cancel(stack.run_id, reason="Stopped."), 5)

    # Asked before the wait, and once more when its node is read while it still works.
    assert (ended.state, asked, _node(stack).state) == (
        WorkflowRunState.CANCELLED,
        [job_id] * 2,
        WorkflowNodeState.INDETERMINATE,
    )


@pytest.mark.asyncio
async def test_a_stop_waits_for_all_its_agents_together_and_not_under_the_runs_lock(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One deadline for every agent of the run, not one each; meanwhile the run's lock is free and no call gets in."""
    agent_count, stop_seconds = 4, 1.0
    monkeypatch.setattr(engine_module, "_STOP_SECONDS", stop_seconds)
    gate, all_started = asyncio.Event(), asyncio.Event()
    started = 0

    async def held() -> None:
        nonlocal started
        started += 1
        if started == agent_count:
            all_started.set()
        await gate.wait()

    stack.child_script(*([Await(held), *answer("late")] for _ in range(agent_count)))
    for index in range(agent_count):
        await stack.submit(f"@{index}", "agent", {"prompt": f"Task {index}"})
    await asyncio.wait_for(all_started.wait(), 10)

    lock, clock = stack.engine.condition(stack.run_id), asyncio.get_running_loop().time
    expected_jobs = {job.job_id for job in _node_jobs(stack)}
    asked: dict[str, float] = {}
    polling = asyncio.Event()
    polled_states: list[tuple[set[str], bool]] = []
    works = agent_nodes_works

    async def ignored(job_id: str, **_options: object) -> None:
        asked.setdefault(job_id, clock())

    def observed_works(runtime: agent_nodes.AgentRuntime | None, job_id: str) -> bool:
        polled_states.append((set(asked), lock.locked()))
        polling.set()
        return works(runtime, job_id)

    monkeypatch.setattr(stack.jobs, "request_cancel", ignored)
    monkeypatch.setattr(engine_module, "works", observed_works)
    stop = asyncio.create_task(stack.engine.cancel(stack.run_id, reason="Stopped."))
    await asyncio.wait_for(polling.wait(), 5)
    assert polled_states
    assert all(state == (expected_jobs, False) for state in polled_states), polled_states
    first_ask, *_, last_ask = asked.values()
    assert last_ask - first_ask < stop_seconds / 2
    assert not stop.done()
    with pytest.raises(SupersededAttemptError):
        await asyncio.wait_for(stack.submit("@4", "agent", _PROMPT), 5)
    assert (lock.locked(), stop.done()) == (False, False)
    ended = await asyncio.wait_for(stop, 5)
    assert all(state == (expected_jobs, False) for state in polled_states), polled_states

    # Count only the time after cancellation reaches the agents. Four sequential waits take four seconds.
    assert clock() - first_ask < 3 * stop_seconds
    states = {node.state for node in stack.store.nodes(stack.run_id)}
    assert (ended.state, states, len(_node_jobs(stack))) == (
        WorkflowRunState.CANCELLED,
        {WorkflowNodeState.INDETERMINATE},
        4,
    )


@pytest.mark.asyncio
async def test_a_run_that_ends_starts_no_agent_in_the_place_its_stopped_agent_leaves(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The script failed while two agents worked and one waited for a place, and one agent ends before the other.

    The place the first gives up, while the end of the run still waits for the second, starts no third agent.
    """
    monkeypatch.setattr(engine_module, "_STOP_SECONDS", 0.5)
    await stack.start(max_concurrent=2)
    stack.child_script(*([Await(asyncio.Event().wait), *answer("late")] for _ in range(2)))
    for key in ("@0", "@1"):
        await stack.submit(key, "agent", {"prompt": f"Task {key}"})
    assert (await stack.submit("@2", "agent", {"prompt": "Never"})).state == "queued"
    slow, cancel, jobs = stack.node_job("@1").job_id, stack.jobs.request_cancel, len(_node_jobs(stack))

    async def all_but_one(job_id: str, *, adapter_patch: Mapping[str, object] | None = None) -> None:
        if job_id != slow:
            await cancel(job_id, adapter_patch=adapter_patch)

    monkeypatch.setattr(stack.jobs, "request_cancel", all_but_one)

    await stack.finish_attempt(error="KeyError: 'x'")

    states = [node.state for node in stack.store.nodes(stack.run_id)]
    assert (states, len(_node_jobs(stack)) - jobs, stack.store.get_run(stack.run_id).state) == (
        [WorkflowNodeState.CANCELLED, WorkflowNodeState.INDETERMINATE, WorkflowNodeState.CANCELLED],
        0,
        WorkflowRunState.FAILED,
    )


@pytest.mark.asyncio
async def test_stop_cannot_be_overtaken_by_access_resolving_for_a_queued_agent(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine holds the run condition during dispatch, so a pending start must refuse, not wait for access."""
    await stack.start(max_concurrent=1)
    gate = _hanging(stack)
    await stack.submit("@0", "agent", _PROMPT)
    assert (await stack.submit("@1", "agent", {"prompt": "Never"})).state == "queued"

    checked, cancelling = asyncio.Event(), asyncio.Event()
    published = False

    def grant(job: BackgroundJob) -> JobGrant:
        if not published and delegation_child(job).workflow_node_key == "@1":
            assert stack.engine.condition(stack.run_id).locked()
            checked.set()
            return "pending"
        return "allowed"

    async def cancel() -> WorkflowRun:
        await checked.wait()
        cancelling.set()
        return await stack.engine.cancel(stack.run_id, reason="Stopped.")

    async def publish() -> None:
        nonlocal published
        await cancelling.wait()
        published = True

    wait = AsyncMock(side_effect=publish)
    monkeypatch.setattr(stack.jobs, "_grant", grant)
    monkeypatch.setattr(stack.jobs, "_wait_for_membership", wait)
    with capture_logs() as logs:
        stop = asyncio.create_task(cancel())
        gate.set()
        ended = await asyncio.wait_for(stop, SETTLE_TIMEOUT_SECONDS)

    assert ended.state is WorkflowRunState.CANCELLED
    assert [delegation_child(job).workflow_node_key for job in _node_jobs(stack)] == ["@0"]
    node = stack.store.get_node(stack.run_id, "@1")
    assert node is not None
    assert (node.state, node.error) == (
        WorkflowNodeState.FAILED,
        {"kind": "refused", "message": "Tool job is not available in this conversation."},
    )
    wait.assert_not_awaited()
    assert [entry for entry in logs if entry.get("event") == "Refused tool-job admission"] == [
        {
            "event": "Refused tool-job admission",
            "log_level": "warning",
            "agent_name": "watcher",
            "tool_name": "watcher",
            "toolkit_name": None,
            "grant": "pending",
        },
    ]


@pytest.mark.asyncio
async def test_the_pass_that_ends_a_stopped_jobs_run_neither_cuts_that_end_short_nor_holds_up_the_next_run(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Maintenance starts the next run before waiting for a stopped run's engine-owned end."""
    monkeypatch.setattr(engine_module, "_STOP_SECONDS", 0.05)
    second = stack.run_id
    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
    first = (await stack.start()).run_id
    _hanging(stack)
    await stack.submit("@0", "agent", _PROMPT)
    set_run(stack.store, first, job_id="a-stopped-job")
    assert [run.run_id for run in stack.store.list_runs(include_finished=False)] == [first, second]

    stop_asked, release_stop, second_launched = asyncio.Event(), asyncio.Event(), asyncio.Event()
    real_launch = stack.engine.launch

    async def ignored(_job_id: str, **_options: object) -> None:
        stop_asked.set()
        await release_stop.wait()

    async def observed_launch(*args: Any, **kwargs: Any) -> object:  # noqa: ANN401 - forward launch options.
        run = await real_launch(*args, **kwargs)
        if run.run_id == second:
            second_launched.set()
        return run

    monkeypatch.setattr(stack.jobs, "request_cancel", ignored)
    monkeypatch.setattr(stack.engine, "launch", observed_launch)
    monkeypatch.setattr(
        workflow_runtime,
        "workflow_job_standing",
        lambda _paths, job_id: "stopped" if job_id == "a-stopped-job" else "ended",
    )
    script_runtime = SimpleNamespace(
        pass_timeout_seconds=2.0,
        runtime_paths=stack.context.runtime_paths,
        retention_seconds=3600,
    )
    lifecycle = WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=script_runtime)  # type: ignore[arg-type]

    with maintenance_deadline(monkeypatch) as (deadline, budgets):
        passing = asyncio.create_task(lifecycle._maintain())
        try:
            await asyncio.wait_for(asyncio.gather(stop_asked.wait(), second_launched.wait()), SETTLE_TIMEOUT_SECONDS)
            assert not passing.done()
            assert stack.store.get_run(first).state is not WorkflowRunState.CANCELLED

            deadline.reschedule(asyncio.get_running_loop().time())
            await asyncio.wait_for(passing, SETTLE_TIMEOUT_SECONDS)
            assert deadline.expired()
            assert budgets == [script_runtime.pass_timeout_seconds / 2]
            assert [stack.store.get_run(run_id).attempt for run_id in (first, second)] == [1, 2]
            assert stack.store.get_run(first).state is not WorkflowRunState.CANCELLED
        finally:
            release_stop.set()
            passing.cancel()
            await asyncio.gather(passing, return_exceptions=True)

    await stack.until(lambda: stack.store.get_run(first).state is WorkflowRunState.CANCELLED)
    assert _node(stack).state is WorkflowNodeState.INDETERMINATE


@pytest.mark.asyncio
async def test_agent_whose_job_wrote_before_its_handle_was_stamped_is_not_run_again_by_a_stop_that_cannot_read_it(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job handle without the mark that it was handed over proves nothing: the job starts before the mark is saved.

    The reproducer of the third verification (Astra B3): the job is admitted, writes and completes, and MindRoom
    dies before the node's handle says `dispatched`. A Stop while no job runtime can read the job then ends the node.
    """
    real_start = stack.jobs.start

    async def admitted(*args: Any, **kwargs: Any) -> object:  # noqa: ANN401
        held = await real_start(*args, **kwargs)
        await asyncio.Event().wait()
        return held

    monkeypatch.setattr(stack.jobs, "start", admitted)
    request = {"prompt": "Record one line."}
    stack.child_script(calls(tool_call("append", "one", line="once")), answer("recorded"))
    submitting = asyncio.create_task(stack.submit("@0", "agent", request))
    await stack.until(lambda: stack.counting_tool.lines == ["once"])
    await stack.until(lambda: stack.node_job("@0").status == "completed")
    assert _node(stack).handle.dispatched is False
    await stack.kill()
    await asyncio.gather(submitting, return_exceptions=True)
    monkeypatch.setattr(stack.engine, "agents", lambda: None)

    await stack.engine.cancel(stack.run_id, reason="Stopped while jobs were off.")

    assert _node(stack).state is WorkflowNodeState.INDETERMINATE
    unknown_spend = [{"cost_usd": None, "cost_unknown": True, "cost_unreadable": True}]
    assert stack.tree_usage_entries() == unknown_spend
    monkeypatch.undo()
    await stack.resume(stack.run_id)
    stack.child_script(calls(tool_call("append", "two", line="once")), answer("recorded"))
    with pytest.raises(NodeFailed):
        await stack.result("@0", "agent", request)
    assert stack.counting_tool.lines == ["once"]
    assert stack.tree_usage_entries() == unknown_spend


@pytest.mark.asyncio
async def test_a_stop_of_several_agents_says_of_each_what_its_own_turn_did(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The agents end together, and then each node is read: only the one whose turn called a tool is not run again."""
    wrote, gate = asyncio.Event(), asyncio.Event()

    async def held() -> None:
        wrote.set()
        await gate.wait()

    waits = ([Await(gate.wait), *answer("late")] for _ in range(2))
    stack.child_script(calls(tool_call("append", "c1", line="a")), [Await(held), *answer("done")], *waits)
    await stack.submit("@0", "agent", _PROMPT)
    await asyncio.wait_for(wrote.wait(), 5)
    for key in ("@1", "@2"):
        await stack.submit(key, "agent", {"prompt": f"Task {key}"})
    lock, cancel, locked = stack.engine.condition(stack.run_id), stack.jobs.request_cancel, []

    async def recorded(job_id: str, *, adapter_patch: Mapping[str, object] | None = None) -> None:
        locked.append(lock.locked())
        await cancel(job_id, adapter_patch=adapter_patch)

    monkeypatch.setattr(stack.jobs, "request_cancel", recorded)

    await stack.engine.cancel(stack.run_id, reason="Stopped.")

    states = {node.key: node.state for node in stack.store.nodes(stack.run_id)}
    assert (states, locked, {job.status for job in _node_jobs(stack)}) == (
        {
            "@0": WorkflowNodeState.INDETERMINATE,
            "@1": WorkflowNodeState.CANCELLED,
            "@2": WorkflowNodeState.CANCELLED,
        },
        [False] * 3,
        {"cancelled"},
    )


@pytest.mark.asyncio
async def test_a_call_that_replaces_a_working_agent_that_made_a_call_is_not_run_unasked(stack: WorkflowStack) -> None:
    """An edit changed the call of an agent that still works: its job is stopped, and what it did decides the rest."""
    gate = asyncio.Event()
    stack.child_script(calls(tool_call("append", "c1", line="a")), [Await(gate.wait), *answer("done")])
    await stack.submit("@0", "agent", _PROMPT)
    await stack.until(lambda: stack.counting_tool.lines == ["a"])
    await _replayed(stack)

    stack.child_script(calls(tool_call("append", "c2", line="a")), answer("edited"))
    with pytest.raises(ScriptRuntimeUnavailableError):
        await stack.submit("@0", "agent", {"prompt": "An edited prompt."})
    await wait_for_status(stack.jobs, stack.node_job("@0").job_id, "cancelled")
    with pytest.raises(NodeFailed) as refused:
        await stack.result("@0", "agent", {"prompt": "An edited prompt."})

    assert (refused.value.kind, stack.counting_tool.lines, _node(stack).generation) == ("indeterminate", ["a"], 1)


@pytest.mark.asyncio
async def test_cancelling_one_node_job_fails_only_that_node(stack: WorkflowStack) -> None:
    """Stop on one agent ends that agent: its call raises `cancelled`, and the run goes on."""
    _hanging(stack)
    receipt = await stack.submit("@0", "agent", _PROMPT)
    await stack.jobs.cancel(stack.node_job("@0").job_id, owner=stack.context.execution_identity, depth=0)

    while receipt.state == "running":
        receipt = await nodes_module.node_receipt(stack.engine, stack.attempt, receipt.id, wait=5)

    assert (receipt.state, receipt.error and receipt.error["kind"]) == ("cancelled", "cancelled")
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING
    stack.child_script(answer("next"))
    assert await stack.result("@1", "agent", {"prompt": "Go on"}) == "next"


@pytest.mark.asyncio
async def test_timeout_cancels_the_child_and_waits_for_it_to_end(stack: WorkflowStack) -> None:
    """After its seconds of work the turn is stopped; the node fails as `timeout` once the job has ended."""
    _hanging(stack)

    with pytest.raises(NodeFailed) as failed:
        await stack.result("@0", "agent", _PROMPT, {"timeout": 0.05})

    assert (failed.value.kind, stack.node_job("@0").status) == ("timeout", "cancelled")
    assert _node(stack).state is WorkflowNodeState.FAILED
    assert failed.value.receipt.error == {"kind": "timeout", "message": agent_nodes._TIMED_OUT}


@pytest.mark.asyncio
async def test_deadline_retries_a_failed_external_stop_drain(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The deadline retries an already requested Stop without taking credit for it."""
    await_child, cleanup = agent_nodes.await_child, stack.jobs._cleanup
    stopped = asyncio.Event()
    drains = 0

    async def wait_after_stop(*args: Any, **kwargs: Any) -> object:  # noqa: ANN401 - forwarded wait options.
        await stopped.wait()
        return await await_child(*args, **kwargs)

    async def fail_first_drain(entry: tool_job_runtime._Entry) -> BackgroundOutcome | None:
        nonlocal drains
        drains += 1
        if drains == 1:
            msg = "Could not drain the stopped job."
            raise tool_job_runtime.JobRecoveryBlockedError(msg)
        return await cleanup(entry)

    monkeypatch.setattr(agent_nodes, "await_child", wait_after_stop)
    monkeypatch.setattr(stack.jobs, "_cleanup", fail_first_drain)
    _hanging(stack)
    receipt = await stack.submit("@0", "agent", _PROMPT, {"timeout": 0.05})
    job_id = stack.node_job("@0").job_id
    await stack.jobs.cancel(job_id, owner=stack.context.execution_identity, depth=0)
    await stack.until(lambda: drains == 1 and stack.jobs._entries[job_id].drain is None)
    assert stack.node_job("@0").status == "cancel_requested"

    stopped.set()
    settled = await asyncio.wait_for(stack.settled(receipt), 5)

    assert (drains, stack.node_job("@0").status, settled.state) == (2, "cancelled", "cancelled")
    assert settled.error is not None
    assert settled.error["kind"] == "cancelled"
    assert "cause" not in settled.error
    assert agent_nodes._WORKFLOW_TIMED_OUT_KEY not in stack.node_job("@0").adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("write_turn", ["none", "current", "earlier"])
async def test_failed_deadline_cancellation_keeps_timeout_cause_only_if_the_agent_may_have_written(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    write_turn: str,
) -> None:
    """A cleanup failure keeps its diagnostic; a write in either turn makes the call unsafe to replay."""
    diagnostic = "The job's cleanup failed."
    waiting = asyncio.Event()
    request = dict(_PROMPT)
    turns = [calls(tool_call("append", "c1", line="a"))] if write_turn != "none" else []
    if write_turn == "earlier":
        request["schema"] = {"type": "boolean"}
        turns.append(answer("not JSON"))

    async def hang() -> None:
        waiting.set()
        await asyncio.Event().wait()

    async def failed_cleanup(_entry: tool_job_runtime._Entry) -> BackgroundOutcome:
        return tool_job_runtime.BackgroundOutcome("failed", diagnostic)

    monkeypatch.setattr(stack.jobs, "_cleanup", failed_cleanup)
    stack.child_script(*turns, [Await(hang), *answer("true")])
    receipt = await stack.submit("@0", "agent", request)
    await asyncio.wait_for(waiting.wait(), SETTLE_TIMEOUT_SECONDS)
    job_id = stack.node_job("@0").job_id
    await stack.jobs.request_cancel(job_id, adapter_patch={agent_nodes._WORKFLOW_TIMED_OUT_KEY: True})
    settled = await stack.settled(receipt)

    assert stack.node_job("@0").status == "failed"
    assert settled.error is not None
    message = str(settled.error["message"])
    if write_turn == "none":
        assert (settled.state, settled.error["kind"]) == ("failed", "failed")
        assert "cause" not in settled.error
        assert agent_nodes._TIMED_OUT not in message
        return

    assert (settled.state, settled.error["kind"]) == ("indeterminate", "indeterminate")
    assert settled.error.get("cause") == "timeout"
    assert "The agent did not finish in time and was stopped." in message
    assert diagnostic in message
    jobs = len(_node_jobs(stack))
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id)
    replayed = await stack.submit("@0", "agent", request)
    assert replayed.error == settled.error
    assert (len(_node_jobs(stack)), _node(stack).generation, stack.counting_tool.lines) == (jobs, 1, ["a"])


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["cancelled", "failed", "completed"])
async def test_unreadable_deadline_job_keeps_timeout_cause_only_after_cancellation_or_failure(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    status: Literal["cancelled", "failed", "completed"],
) -> None:
    """A storage error cannot prove replay safe, or turn a completed job into a timeout."""
    storage_error, cleanup_error = "The session store is locked.", "The job's cleanup failed."

    async def unreadable(*_args: object, **_options: object) -> None:
        raise sqlite3.OperationalError(storage_error)

    async def cleanup(_entry: tool_job_runtime._Entry) -> BackgroundOutcome:
        return tool_job_runtime.BackgroundOutcome(status, cleanup_error if status == "failed" else "The job ended.")

    monkeypatch.setattr(agent_nodes, "read_child_evidence", unreadable)
    monkeypatch.setattr(stack.jobs, "_cleanup", cleanup)
    _hanging(stack)
    with pytest.raises(NodeFailed) as failed:
        await stack.result("@0", "agent", _PROMPT, {"timeout": 0.05})

    job = stack.node_job("@0")
    assert job.status == status
    assert job.adapter[agent_nodes._WORKFLOW_TIMED_OUT_KEY] is True
    assert failed.value.kind == "indeterminate"
    assert storage_error in str(failed.value)
    error = failed.value.receipt.error or {}
    if status == "completed":
        assert "cause" not in error
        assert agent_nodes._TIMED_OUT not in str(failed.value)
    else:
        assert error.get("cause") == "timeout"
        assert agent_nodes._TIMED_OUT in str(failed.value)
    if status == "failed":
        assert cleanup_error in str(failed.value)


@pytest.mark.asyncio
async def test_external_stop_wins_the_race_to_request_cancellation(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timeout waiter that saw the job running cannot relabel a Stop that took the runtime lock first."""
    request_cancel, cleanup = stack.jobs.request_cancel, stack.jobs._cleanup
    release = asyncio.Event()

    async def held_cleanup(entry: tool_job_runtime._Entry) -> BackgroundOutcome | None:
        await release.wait()
        return await cleanup(entry)

    async def stop_first(job_id: str, *, adapter_patch: Mapping[str, object] | None = None) -> None:
        try:
            await request_cancel(job_id)
            assert stack.node_job("@0").status == "cancel_requested"
            await request_cancel(job_id, adapter_patch=adapter_patch)
        finally:
            release.set()

    monkeypatch.setattr(stack.jobs, "_cleanup", held_cleanup)
    monkeypatch.setattr(stack.jobs, "request_cancel", stop_first)
    _hanging(stack)

    with pytest.raises(NodeFailed) as stopped:
        await stack.result("@0", "agent", _PROMPT, {"timeout": 0.05})

    assert stopped.value.kind == "cancelled"
    assert "cause" not in (stopped.value.receipt.error or {})
    assert agent_nodes._WORKFLOW_TIMED_OUT_KEY not in stack.node_job("@0").adapter


@pytest.mark.asyncio
@pytest.mark.parametrize(("work", "kind"), [(0.2, "completed"), (2.6, "indeterminate")])
async def test_timeout_counts_the_work_before_and_after_an_approval_and_not_the_wait(
    gated: WorkflowStack,
    work: float,
    kind: str,
) -> None:
    """The seconds are the turn's working time as a whole: a card does not hand out the full time again.

    The turn that runs out of time had made its approved call by then, so its node is not one to run again.
    """
    cards: JobApprovalCards = gated.cards  # type: ignore[attr-defined]
    busy = Await(partial(asyncio.sleep, work))
    gated.child_script([busy, *calls(tool_call("append", "c1", line="a"))], [busy, *answer("sent")])
    # Each stretch of work fits in the four seconds with room for the turn's own start; two long ones do not.
    receipt = await gated.submit("@0", "agent", _PROMPT, {"timeout": 4.0})
    await asyncio.wait_for(cards.posted.wait(), 10)
    await asyncio.sleep(4.5)
    # The node keeps what the turn has left while it waits, for an attempt that finds it waiting.
    handle = _node(gated).handle
    assert handle is not None
    assert (handle.work_until, 0 < (handle.work_left or 0) < 4.0 - work) == (None, True)
    cards.decision.set_result(BackgroundApprovalDecision("approved", None))

    while receipt.state in ("running", "waiting"):
        receipt = await nodes_module.node_receipt(gated.engine, gated.attempt, receipt.id, wait=10)

    assert (receipt.error["kind"] if receipt.error else receipt.state) == kind


@pytest.mark.asyncio
async def test_work_meter_excludes_human_waits_and_rebases_after_approval(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The meter pauses for the union of in-turn waits and counts only new work in a resumed leg."""
    cards: JobApprovalCards = gated.cards  # type: ignore[attr-defined]
    now = 0.0

    def monotonic() -> float:
        return now

    clock = SimpleNamespace(monotonic=monotonic)
    monkeypatch.setattr(job_control, "time", clock)
    monkeypatch.setattr(loop_hooks, "time", clock)
    monkeypatch.setattr(lifecycle, "monotonic", monotonic)
    first_leg: list[tuple[float, float]] = []
    resumed: list[tuple[float, float]] = []

    def sample(samples: list[tuple[float, float]], seconds: float = 0) -> None:
        nonlocal now
        now += seconds
        observation = running_child_run()
        assert observation is not None
        assert observation.running is not None
        meter = loop_hooks._child_meter_limits(observation.running)
        assert meter is not None
        assert meter.work_time is not None
        samples.append(meter.work_time)

    async def wait_in_turn() -> None:
        job_id = job_control.current_job_id()
        assert job_id is not None
        sample(first_leg, 3)
        async with gated.jobs.human_decision_wait(job_id, kind="user"):
            sample(first_leg, 100)
        sample(first_leg, 3)
        async with gated.jobs.human_decision_wait(job_id, kind="desktop"):
            sample(first_leg, 10)
            async with gated.jobs.human_decision_wait(job_id, kind="secret"):
                sample(first_leg, 10)
            sample(first_leg, 10)
        sample(first_leg, 4)

    async def after_approval() -> None:
        sample(resumed)
        sample(resumed, 4)

    gated.child_script(
        [Await(wait_in_turn), *calls(tool_call("append", "c1", line="a"))],
        [Await(after_approval), *answer("done")],
    )
    receipt = await gated.submit("@0", "agent", _PROMPT, {"timeout": 30.0})
    await asyncio.wait_for(cards.posted.wait(), SETTLE_TIMEOUT_SECONDS)
    await gated.until(lambda: _node(gated).waiting_on == "approval")
    handle = _node(gated).handle
    assert handle is not None
    assert handle.work_left is not None
    now += 200
    cards.decision.set_result(BackgroundApprovalDecision("approved", None))

    assert (await gated.settled(receipt)).result == "done"
    assert first_leg == [(3, 30), (3, 30), (6, 30), (6, 30), (6, 30), (6, 30), (10, 30)]
    assert [elapsed for elapsed, _ in resumed] == [0, 4]
    assert resumed[0][1] == resumed[1][1]
    assert 0 < resumed[0][1] <= handle.work_left


@pytest.mark.asyncio
async def test_approval_wait_does_not_exhaust_schema_correction_working_time(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Approval wait time on turn 1 is not deducted from the schema correction turn's working time (B2)."""
    cards: JobApprovalCards = gated.cards  # type: ignore[attr-defined]
    clock = [1_000_000.0]
    monkeypatch.setattr(engine_module, "time", SimpleNamespace(time=lambda: clock[0], monotonic=time.monotonic))
    monkeypatch.setattr(agent_nodes, "time", SimpleNamespace(time=lambda: clock[0]))
    correction_started, release_correction = asyncio.Event(), asyncio.Event()
    leg_bounds: list[float] = []

    async def observe_bound() -> None:
        observation = running_child_run()
        assert observation is not None
        assert observation.child.node_timeout_seconds is not None
        leg_bounds.append(observation.child.node_timeout_seconds)

    async def hold_correction() -> None:
        await observe_bound()
        correction_started.set()
        await release_correction.wait()

    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    gated.child_script(
        calls(tool_call("append", "c1", line="a")),
        [Await(observe_bound), *answer("not json")],
        [Await(hold_correction), *answer('```json\n{"ok": true}\n```')],
    )
    receipt = await gated.submit("@0", "agent", _PROMPT | {"schema": schema}, {"timeout": 5.0})
    await asyncio.wait_for(cards.posted.wait(), 10)
    await gated.until(
        lambda: (
            (node := _node(gated)).state is WorkflowNodeState.WAITING
            and node.handle is not None
            and node.handle.work_left is not None
        ),
    )
    paused_handle = _node(gated).handle
    assert paused_handle is not None
    assert paused_handle.work_left is not None
    # Advance the wall clock past turn 1's original deadline while waiting for approval.
    clock[0] += 10.0
    cards.decision.set_result(BackgroundApprovalDecision("approved", None))

    await asyncio.wait_for(correction_started.wait(), 10)
    handle = _node(gated).handle
    assert handle is not None
    assert handle.work_until is not None
    assert handle.work_until > clock[0] + 1.0
    assert leg_bounds == pytest.approx([paused_handle.work_left, handle.work_until - clock[0]])
    release_correction.set()

    while receipt.state in ("running", "waiting"):
        receipt = await nodes_module.node_receipt(gated.engine, gated.attempt, receipt.id, wait=10)

    assert (receipt.state, receipt.result) == ("completed", {"ok": True})


@pytest.mark.asyncio
async def test_timeout_is_not_given_again_to_the_attempt_that_finds_the_agent_working(stack: WorkflowStack) -> None:
    """The next attempt waits for the same turn with the time that turn has left, not with all of it."""
    _hanging(stack)
    started = asyncio.get_running_loop().time()
    await stack.submit("@0", "agent", _PROMPT, {"timeout": 3.0})
    await asyncio.sleep(2.0)
    await _replayed(stack)

    with pytest.raises(NodeFailed) as failed:
        await stack.result("@0", "agent", _PROMPT, {"timeout": 3.0})

    assert (failed.value.kind, asyncio.get_running_loop().time() - started < 4.5) == ("timeout", True)


@pytest.mark.asyncio
async def test_timeout_stops_the_agent_also_while_no_attempt_waits_for_it(stack: WorkflowStack) -> None:
    """The working time is the turn's, not an attempt's: the turn is stopped on time between two attempts too.

    The attempt that comes then finds a call that was stopped, and runs it again, as after any timeout.
    """
    _hanging(stack)
    await stack.submit("@0", "agent", _PROMPT, {"timeout": 1.0})
    job_id = stack.node_job("@0").job_id

    await _replayed(stack)

    await asyncio.wait_for(wait_for_status(stack.jobs, job_id, "cancelled"), 5)
    stack.child_script(answer("second try"))
    answers: list[object] = []
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        while not answers:
            # Asked again, as the script's SDK does, while the wait that stopped the turn gives its outcome back.
            with suppress(ScriptRuntimeUnavailableError):
                answers.append(await stack.result("@0", "agent", _PROMPT))
            await asyncio.sleep(0.05)
    assert (answers, _node(stack).generation) == (["second try"], 2)


@pytest.mark.asyncio
async def test_run_is_waiting_again_for_the_attempt_that_finds_its_timed_agent_waiting_for_a_person(
    gated: WorkflowStack,
) -> None:
    """The next attempt starts as running; the agent it attaches to still waits for the same card, and so does the run."""
    cards: JobApprovalCards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "c1", line="a")), answer("sent"))
    await gated.submit("@0", "agent", _PROMPT, {"timeout": 30.0})
    await gated.until(lambda: gated.store.get_run(gated.run_id).state is WorkflowRunState.WAITING)
    await _replayed(gated)
    assert gated.store.get_run(gated.run_id).state is WorkflowRunState.RUNNING

    await gated.submit("@0", "agent", _PROMPT, {"timeout": 30.0})

    assert (gated.store.get_run(gated.run_id).state, _node(gated).state) == (
        WorkflowRunState.WAITING,
        WorkflowNodeState.WAITING,
    )
    cards.decision.set_result(BackgroundApprovalDecision("approved", None))
    assert await gated.result("@0", "agent", _PROMPT, {"timeout": 30.0}) == "sent"


@pytest.mark.asyncio
async def test_node_jobs_are_in_no_list_no_room_state_and_no_follow_up(stack: WorkflowStack) -> None:
    """The run reports its agents: their jobs are no jobs of the owner's conversation, live or ended, read or not."""
    owner = stack.context.execution_identity
    key = ConversationKey(owner.recipient, str(owner.room_id), owner.resolved_thread_id, str(owner.requester_id), False)
    gate = _hanging(stack, "unread")
    await stack.submit("@0", "agent", _PROMPT)
    live = stack.jobs.retained_jobs()

    assert [job.status for job in live] == ["running"]
    assert _jobs_state_content(live) == {"jobs": [], "total": 0}
    assert await stack.jobs.list_jobs(owner=owner, depth=0) == []
    assert conversation_jobs(stack.jobs, room_id=str(owner.room_id), thread_id=None) == []
    # The engine stops waiting, as a primary that dies does, and the job ends with nobody to acknowledge it.
    await stack.engine.close()
    gate.set()
    await wait_for_status(stack.jobs, stack.node_job("@0").job_id, "completed")
    ended = stack.jobs.retained_jobs()

    assert [(job.status, job.consumed) for job in ended] == [("completed", False)]
    assert stack.jobs.follow_up_candidate_revisions() == {}
    assert await stack.jobs.ended_jobs(key) == ()
    assert await stack.jobs.list_jobs(owner=owner, depth=0) == []


@pytest.mark.asyncio
async def test_job_of_a_call_is_deleted_after_its_retention_once_the_call_has_its_outcome(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A node's job is kept while its call still waits for it, and goes the way of every old job after that."""
    monkeypatch.setattr(tool_job_runtime, "_ENDED_JOB_RETENTION", timedelta(0))
    gate = _hanging(stack, "kept until read")
    await stack.submit("@0", "agent", _PROMPT)
    job_id = stack.node_job("@0").job_id
    # The attempt ends, and the job after it: no attempt has read its answer into the node yet.
    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
    await stack.engine.settle(stack.store.get_run(stack.run_id), replay=True)
    gate.set()
    await wait_for_status(stack.jobs, job_id, "completed")

    await stack.coordinator._expire_ended_jobs()
    assert [job.job_id for job in _node_jobs(stack)] == [job_id]
    assert await stack.maintain() == [stack.run_id]
    assert (await stack.submit("@0", "agent", _PROMPT)).result == "kept until read"
    await stack.until(lambda: stack.node_job("@0").consumed)
    await stack.coordinator._expire_ended_jobs()

    assert _node_jobs(stack) == []


@pytest.mark.asyncio
async def test_large_answer_is_saved_whole_before_the_job_is_acknowledged(stack: WorkflowStack) -> None:
    """The node holds the whole answer, far beyond what a job keeps of its result."""
    text = "{" + ", ".join(f'"key{index}": "{"v" * 90}"' for index in range(2000)) + "}"
    stack.child_script(answer(text, chunk=50_000))

    assert await stack.result("@0", "agent", _PROMPT) == text

    await stack.until(lambda: stack.node_job("@0").consumed)
    assert len(text) > 200_000


@pytest.mark.asyncio
async def test_the_job_snapshot_holds_the_label_not_the_prompt(stack: WorkflowStack) -> None:
    """The child's task, which every snapshot of its job repeats, is the node's label; the model is sent the prompt."""
    prompt = "Summarize this. " + "word " * 40_000
    model = stack.child_script(answer("short"))

    assert await stack.result("@0", "agent", {"prompt": prompt}) == "short"

    child = delegation_child(stack.node_job("@0"))
    # Cut by the redactor, which says so in the label's last characters.
    assert (child.task, len(child.task)) == (f"{prompt[:65]}... [truncated]", 80)
    sent = [str(message.content) for message in model.requests[0].messages if message.role == "user"]
    assert prompt in sent[-1]


@pytest.mark.asyncio
async def test_empty_agent_prompt_does_not_fall_back_to_a_display_label(stack: WorkflowStack) -> None:
    """Even an empty prompt is distinct from the label shown on the delegation job."""
    model = stack.child_script(answer("short"))
    label = "Display caption"
    with pytest.raises(NodeFailed, match="Cannot delegate an empty task"):
        await stack.result("@0", "agent", {"prompt": ""}, {"label": label})
    assert delegation_child(stack.node_job("@0")).task == label
    assert model.requests == []


@pytest.mark.asyncio
async def test_label_of_a_call_without_a_name_is_the_first_line_of_its_prompt_without_its_secrets(
    stack: WorkflowStack,
) -> None:
    """The label goes where the prompt does not: into the job, the room and the run's view. It is one redacted line."""
    stack.child_script(answer("done"))

    await stack.result("@0", "agent", {"prompt": "\nDeploy with password=placeholder-not-a-secret now.\nThen report."})

    label = "Deploy with password=***redacted***"
    assert (_node(stack).label, delegation_child(stack.node_job("@0")).task) == (label, label)
    # A credential that the label's end would cut in two is masked whole, in a label the script gave as well.
    url = "https://user:placeholder-pass"
    cut = f"Fetch {'x' * (74 - len(url))}{url}@host.example/path"
    assert cut.index("@") == 80
    stack.child_script(answer("done"), answer("done"))
    await stack.result("@1", "agent", {"prompt": cut})
    await stack.result("@2", "agent", {"prompt": "Go"}, {"label": cut})
    assert [
        ("placeholder-pass" in node.label, len(node.label) <= 80) for node in (_node(stack, "@1"), _node(stack, "@2"))
    ] == [
        (False, True),
        (False, True),
    ]


@pytest.mark.asyncio
async def test_plain_copy_inherits_the_owners_tools(stack: WorkflowStack) -> None:
    """A copy of the owner is offered what the owner is: its own tools and the workflow toolkit, one level deeper."""
    model = stack.child_script(answer("done"))

    await stack.result("@0", "agent", _PROMPT)

    assert {"append", "run_shell_command", "workflow_read", "workflow_write"} <= set(offered_tools(model)[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(("tools", "offered"), [([], []), (["counter"], ["append"])])
async def test_narrowed_copy_is_offered_the_tools_its_call_lists_and_no_other(
    stack: WorkflowStack,
    tools: list[str],
    offered: list[str],
) -> None:
    """`tools=[...]` with `system_prompt=` narrows the copy, and an empty list leaves it no tool at all."""
    model = stack.child_script(answer("done"))

    await stack.result("@0", "agent", _PROMPT | {"system": "Only summarize.", "tools": tools})

    persona = delegation_child(stack.node_job("@0")).persona
    assert persona is not None
    assert (list(persona.tools or ()), persona.tools is not None) == (tools, True)
    assert [name for name in offered_tools(model)[0] if name in ("append", "run_shell_command", "workflow")] == (
        offered
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "refusal"),
    [
        ({"model": "opus5"}, "Cannot delegate: Unknown model 'opus5'. Available models: default."),
        ({"agent": "stranger"}, "Cannot delegate to 'stranger': it is no longer an allowed target."),
        ({"agent": "nobody"}, "Cannot delegate to 'nobody': that agent is not allowed to reply to you."),
        ({"tools": ["shell"]}, "tools, skills and knowledge narrow a copy only together with system_prompt=."),
        ({"tools": []}, "tools, skills and knowledge narrow a copy only together with system_prompt=."),
        ({"knowledge": []}, "tools, skills and knowledge narrow a copy only together with system_prompt=."),
        ({"dedicated_worker": True}, "Cannot delegate: watcher may not run subagents in dedicated workers."),
    ],
)
async def test_turn_that_delegation_refuses_is_refused_and_starts_no_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, object],
    refusal: str,
) -> None:
    """The rules of `run_subagent` decide, with their own sentences, as kind `refused`; the options reach them."""
    with workflow_stack(tmp_path, extra_tools=("workflow",), other_agents=("stranger",)) as stack:
        # Its bot is up and knows its rooms, and the run's room is not one of them.
        stack.bot_rooms["stranger"] = ("!elsewhere:example.test",)
        stack._open()
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()

        with pytest.raises(NodeFailed, match=refusal.replace("(", r"\(")) as refused:
            await stack.result("@0", "agent", _PROMPT | options)

        assert (refused.value.kind, _node_jobs(stack), _node(stack).state) == ("refused", [], WorkflowNodeState.FAILED)
        again = await stack.submit("@0", "agent", _PROMPT | options)
        assert (again.state, _node(stack).generation) == ("failed", 1)
        await stack.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["helper", "roommate"])
async def test_another_agent_runs_as_configured_when_the_run_may_run_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    """`agent_name=` runs an agent the owner may delegate to, or one whose bot is in the run's room, with its own tools."""
    names = ("helper", "roommate")
    with workflow_stack(tmp_path, extra_tools=("workflow",), other_agents=names, delegate_to=("helper",)) as stack:
        stack.bot_rooms = {"roommate": (stack.context.room_id,)}
        stack._open()
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()
        model = stack.child_script(answer("from the other agent"), agent=target)

        assert await stack.result("@0", "agent", _PROMPT | {"agent": target}) == "from the other agent"

        child = delegation_child(stack.node_job("@0"))
        assert (child.child_agent_name, child.caller_agent_name, stack.node_job("@0").tool_name) == (
            target,
            "watcher",
            target,
        )
        assert "workflow" not in offered_tools(model)[0]
        await stack.close()


@pytest.mark.asyncio
async def test_room_agent_whose_bot_has_not_synced_is_asked_for_again_and_runs_once_it_has(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a restart the owner's bot may be ready before the target's: the call is not ready, and saves nothing."""
    with workflow_stack(tmp_path, extra_tools=("workflow",), other_agents=("roommate",)) as stack:
        stack.bot_rooms = {"roommate": (stack.context.room_id,)}
        stack.unsynced = {"roommate"}
        stack._open()
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()
        stack.child_script(answer("here now"), agent="roommate")

        with pytest.raises(ScriptRuntimeUnavailableError, match="'roommate'"):
            await stack.submit("@0", "agent", _PROMPT | {"agent": "roommate"})
        assert (stack.store.get_node(stack.run_id, "@0"), _node_jobs(stack)) == (None, [])
        stack.context.orchestrator.agent_bots["roommate"].first_sync_complete = True  # type: ignore[union-attr]

        assert await stack.result("@0", "agent", _PROMPT | {"agent": "roommate"}) == "here now"
        await stack.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("resolved", ["allowed", "denied"])
async def test_answer_of_a_job_that_cannot_be_read_yet_is_not_taken(stack: WorkflowStack, resolved: JobGrant) -> None:
    """While the requester's access to the job is unresolved, its ended turn is no result: the node waits for the answer."""
    gate = _hanging(stack, "unread")
    await stack.submit("@0", "agent", _PROMPT)
    stack.admission = "pending"
    gate.set()
    await wait_for_status(stack.jobs, stack.node_job("@0").job_id, "completed")
    await asyncio.sleep(0.3)
    assert (_node(stack).state, _node(stack).result) == (WorkflowNodeState.RUNNING, None)
    stack.admission = resolved

    if resolved == "allowed":
        assert await stack.result("@0", "agent", _PROMPT) == "unread"
    else:
        with pytest.raises(NodeFailed) as refused:
            await stack.result("@0", "agent", _PROMPT)
        # The turn ended, whatever it did: a read that is denied does not say that it did nothing.
        assert (refused.value.kind, _node(stack).result) == ("indeterminate", None)


@pytest.mark.asyncio
async def test_agent_whose_handle_never_got_its_mark_is_not_run_again_when_its_answer_may_not_be_read(
    stack: WorkflowStack,
) -> None:
    """A denied read of a job the runtime holds proves nothing, with or without the mark that it was handed over.

    The primary died right after the job was admitted, so the saved handle has no mark, and the job wrote.
    """
    gate = asyncio.Event()
    stack.child_script(calls(tool_call("append", "c1", line="a")), [Await(gate.wait), *answer("done")])
    await stack.submit("@0", "agent", _PROMPT)
    stack.admission = "pending"
    gate.set()
    await wait_for_status(stack.jobs, stack.node_job("@0").job_id, "completed")
    node, epoch = _node(stack), stack.store.get_run(stack.run_id).epoch
    unstamped = replace(node.handle, dispatched=False)
    assert stack.store.update_node(stack.run_id, "@0", node.generation, epoch, handle=unstamped)
    await stack.restart(kill=True)
    stack.admission = "denied"
    assert await stack.recover() == [stack.run_id]
    stack.child_script(calls(tool_call("append", "c2", line="a")), answer("again"))

    with pytest.raises(NodeFailed) as blocked:
        await stack.result("@0", "agent", _PROMPT)

    assert (blocked.value.kind, _node(stack).handle.dispatched, stack.counting_tool.lines) == (
        "indeterminate",
        False,
        ["a"],
    )
    assert "Tool job is not available in this conversation." in str(blocked.value)
    assert "cause" not in (blocked.value.receipt.error or {})
    stack.admission = "allowed"
    await _replayed(stack)
    with pytest.raises(NodeFailed) as still:
        await stack.result("@0", "agent", _PROMPT)
    assert (still.value.kind, _node(stack).generation, stack.counting_tool.lines) == ("indeterminate", 1, ["a"])


@pytest.mark.asyncio
async def test_agent_whose_answer_may_not_be_read_is_not_run_again_once_it_may(stack: WorkflowStack) -> None:
    """A denied read of an ended turn proves no failure: the call waits for a resume that names it, and writes once."""
    gate = asyncio.Event()
    stack.child_script(calls(tool_call("append", "c1", line="a")), [Await(gate.wait), *answer("done")])
    await stack.submit("@0", "agent", _PROMPT)
    stack.admission = "pending"
    gate.set()
    await wait_for_status(stack.jobs, stack.node_job("@0").job_id, "completed")
    stack.admission = "denied"
    with pytest.raises(NodeFailed):
        await stack.result("@0", "agent", _PROMPT)
    stack.admission = "allowed"
    stack.child_script(calls(tool_call("append", "c2", line="a")), answer("again"))

    await _replayed(stack)

    with pytest.raises(NodeFailed) as blocked:
        await stack.result("@0", "agent", _PROMPT)
    assert (blocked.value.kind, _node(stack).generation, stack.counting_tool.lines) == ("indeterminate", 1, ["a"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "args", "result"),
    [("agent", _PROMPT, "done"), ("tool", tool_args("counter", "append", line="a"), "appended")],
)
async def test_call_is_waited_for_also_when_the_look_at_its_run_failed_as_it_started(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    args: dict[str, object],
    result: str,
) -> None:
    """The call is the engine's from its insert: what fails after that fails the request, and the call still ends."""
    stack.child_script(answer("done"))
    states, failed = stack.store.node_states, []

    def fails_once(run_id: str, attempt: int) -> object:
        if not failed:
            failed.append(run_id)
            msg = "database is locked"
            raise sqlite3.OperationalError(msg)
        return states(run_id, attempt)

    monkeypatch.setattr(stack.store, "node_states", fails_once)

    with pytest.raises(sqlite3.OperationalError):
        await stack.submit("@0", kind, args)

    assert await asyncio.wait_for(stack.result("@0", kind, args), 10) == result


@pytest.mark.asyncio
async def test_engine_that_closes_while_an_agent_starts_begins_no_wait_for_it(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A closed engine starts no task: the job is the next start's to continue, not settled from how the stop left it."""
    start, at_start = stack.jobs.start, asyncio.Event()

    async def started_then_held(job_id: str, **options: Any) -> None:  # noqa: ANN401 - the runtime's own options.
        _, claim = await start(job_id, **options)
        await stack.jobs.release_wait(job_id, claim)
        at_start.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(stack.jobs, "start", started_then_held)
    _hanging(stack)
    request = asyncio.create_task(stack.submit("@0", "agent", _PROMPT))
    await at_start.wait()

    await stack.engine.close()

    with pytest.raises(asyncio.CancelledError):
        await request
    assert not any(st.tasks for st in stack.engine._runs.values())
    assert not stack.engine._admissions
    assert (_node(stack).state, stack.node_job("@0").status) == (WorkflowNodeState.RUNNING, "running")


async def _ended_between_attempts(stack: WorkflowStack) -> None:
    """Let the call's turn end while no attempt waits for it, have its owner collect the job, and unsettle the access."""
    gate = _hanging(stack)
    await stack.submit("@0", "agent", _PROMPT)
    await _replayed(stack)
    gate.set()
    job_id, owner = stack.node_job("@0").job_id, stack.context.execution_identity
    await wait_for_status(stack.jobs, job_id, "completed")
    collected = await stack.jobs.wait(job_id, owner=owner, depth=0)
    await stack.jobs.acknowledge_wait(job_id, collected.claim)
    assert stack.node_job("@0").consumed
    stack.admission = "pending"


@pytest.mark.asyncio
async def test_answer_that_was_collected_before_is_read_only_with_the_access_of_now(stack: WorkflowStack) -> None:
    """That somebody read the job once grants nothing: the replay is asked to come back until the access is resolved."""
    await _ended_between_attempts(stack)

    with pytest.raises(ScriptRuntimeUnavailableError):
        await stack.result("@0", "agent", _PROMPT)

    assert (_node(stack).state, _node(stack).result) == (WorkflowNodeState.RUNNING, None)
    stack.admission = "allowed"
    assert await stack.result("@0", "agent", _PROMPT) == "late"


@pytest.mark.asyncio
async def test_stop_of_a_run_whose_ended_agent_cannot_be_read_ends_it_without_the_answer(stack: WorkflowStack) -> None:
    """A Stop waits for nobody's access: the call it cannot read may have run, and the run ends at once."""
    await _ended_between_attempts(stack)
    with pytest.raises(ScriptRuntimeUnavailableError):
        await stack.result("@0", "agent", _PROMPT)

    await asyncio.wait_for(stack.engine.cancel(stack.run_id, reason="Stopped."), 5)

    node = _node(stack)
    assert (node.state, node.result) == (WorkflowNodeState.INDETERMINATE, None)
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.CANCELLED


@pytest.mark.asyncio
async def test_agents_of_a_run_that_a_subagent_started_are_one_level_below_it(stack: WorkflowStack) -> None:
    """The run keeps the depth of the agent that started it, so the limit on nested subagents counts its agents too."""
    stack.child_script(answer("deep"))
    await stack.engine.launch(stack.reserve(depth=1).run_id, stack.context)
    assert await stack.result("@0", "agent", _PROMPT) == "deep"
    job = stack.node_job("@0")
    assert (job.depth, delegation_child(job).depth) == (1, 2)

    await stack.engine.launch(stack.reserve(depth=3).run_id, stack.context)
    with pytest.raises(NodeFailed, match="the maximum delegation depth was reached") as refused:
        await stack.result("@0", "agent", _PROMPT)
    assert refused.value.kind == "refused"


@pytest.mark.asyncio
async def test_name_that_is_an_agent_logs_that_it_does_not_select_an_agent(stack: WorkflowStack) -> None:
    """`name="watcher"` runs a copy of the owner under that label, and the run says how to pick an agent."""
    stack.child_script(answer("a"), answer("b"))

    await stack.result("@0", "agent", _PROMPT | {"name": "watcher"}, {"name": "watcher"})
    await stack.result("@1", "agent", _PROMPT | {"name": "notes"}, {"name": "notes"})

    assert stack.store.log(stack.run_id) == [
        'name="watcher" only labels or addresses the node; it does not select an agent. '
        'Use agent_name="watcher" to run that agent.',
    ]
    assert (_node(stack).label, _node(stack, "@1").label) == ("watcher", "notes")


@pytest.mark.asyncio
async def test_agent_without_a_job_runtime_is_refused(tmp_path: Path) -> None:
    """Where background tool jobs are off, a run cannot run agents, and its script is told why."""
    with workflow_stack(tmp_path) as stack:
        await stack.start()

        with pytest.raises(NodeFailed, match=r"background_tool_jobs\.enabled") as refused:
            await stack.result("@0", "agent", _PROMPT)

        assert refused.value.kind == "refused"
        await stack.engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("tools", "kind"), [(False, "interrupted"), (True, "indeterminate")])
async def test_child_stopped_by_a_config_reload_is_not_saved_as_a_result(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    tools: bool,
    kind: str,
) -> None:
    """A turn that a reload stopped ends with a notice, which is no answer: the call is safe to run again only if it called no tool."""
    monkeypatch.setattr(agent_nodes, "reload_stopped_child_result", lambda _child, _record: "Stopped for a reload.")
    turns = [calls(tool_call("append", "c1", line="a")), answer("notice")] if tools else [answer("notice")]
    stack.child_script(*turns)

    with pytest.raises(NodeFailed) as stopped:
        await stack.result("@0", "agent", _PROMPT)

    states = {"interrupted": WorkflowNodeState.FAILED, "indeterminate": WorkflowNodeState.INDETERMINATE}
    assert (stopped.value.kind, _node(stack).state, _node(stack).result) == (kind, states[kind], None)
    assert "cause" not in (stopped.value.receipt.error or {})
    if not tools:
        # What the script reads says what a script can do, not what a caller in a chat could.
        assert str(stopped.value) == "The agent was stopped before it started a tool call. A resume runs it again."
    else:
        assert "Stopped for a reload." in str(stopped.value)
    assert stack.counting_tool.lines == (["a"] if tools else [])


@pytest.mark.asyncio
async def test_child_that_needs_approval_waits_and_resumes(gated: WorkflowStack) -> None:
    """While the agent's call waits for a person its node and its run are waiting; the approved call runs once."""
    cards: JobApprovalCards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "c1", line="a")), answer("sent"))
    receipt = await gated.submit("@0", "agent", _PROMPT)
    await asyncio.wait_for(cards.posted.wait(), 10)
    await gated.until(lambda: gated.store.get_run(gated.run_id).state is WorkflowRunState.WAITING)

    node = _node(gated)
    assert (node.state, node.waiting_on, gated.counting_tool.lines) == (WorkflowNodeState.WAITING, "approval", [])
    waiting = await nodes_module.node_receipt(gated.engine, gated.attempt, receipt.id, wait=0)
    assert waiting.state == "waiting"
    cards.decision.set_result(BackgroundApprovalDecision("approved", None))

    assert await gated.result("@0", "agent", _PROMPT) == "sent"
    assert (gated.counting_tool.lines, _node(gated).waiting_on) == (["a"], None)
    assert gated.store.get_run(gated.run_id).state is WorkflowRunState.RUNNING


@pytest.mark.asyncio
async def test_workflow_agent_persists_provider_call_attribution_across_approval(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The workflow ID survives storage and belongs to calls both before and after a node's approval pause."""
    model = gated.child_script(
        calls(tool_call("append", "c1", line="a"), metrics=usage(11, 3)),
        answer("sent", usage(17, 5)),
    )
    install_model_providers(monkeypatch, {"default": pipeline_provider(model)})
    cards: JobApprovalCards = gated.cards  # type: ignore[attr-defined]
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await gated.submit("@0", "agent", _PROMPT)
        await cards.posted.wait()
        cards.decision.set_result(BackgroundApprovalDecision("approved", None))
        assert await gated.result("@0", "agent", _PROMPT) == "sent"

    detail = json.loads(await gated.call("workflow_read", action="node", run_id=gated.run_id, node_id="n1"))
    assert detail["runtime"]["steps"] == 2
    child = delegation_child(gated.node_job("@0"))
    run = await read_child_run(child, gated.context.config, gated.context.runtime_paths)
    assert run is not None
    assert (run.metadata or {}).get("workflow_run_id") == gated.run_id
    assert [call.workflow_run_id for call in run.provider_calls] == [gated.run_id, gated.run_id]


@pytest.mark.asyncio
async def test_run_whose_agent_waits_for_a_person_is_running_while_a_tool_of_it_works(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run waits only while nothing of it works: a tool that starts beside the waiting agent makes it running."""
    cards: JobApprovalCards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "c1", line="a")), answer("sent"))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: gated.store.get_run(gated.run_id).state is WorkflowRunState.WAITING)
    release, broker = asyncio.Event(), type(gated.engine.broker)
    execute = broker.execute_for_workflow

    async def held(*args: Any, **options: Any) -> object:  # noqa: ANN401
        await release.wait()
        return await execute(*args, **options)

    monkeypatch.setattr(broker, "execute_for_workflow", held)

    # A call that asks nobody, so nothing but its start says that the run works again.
    await gated.submit("@1", "tool", tool_args("counter", "count"))

    assert gated.store.get_run(gated.run_id).state is WorkflowRunState.RUNNING
    release.set()
    await gated.until(lambda: gated.store.get_run(gated.run_id).state is WorkflowRunState.WAITING)
    cards.decision.set_result(BackgroundApprovalDecision("approved", None))
    assert await gated.result("@0", "agent", _PROMPT) == "sent"


@pytest.mark.asyncio
async def test_denied_card_denies_the_call_and_the_child_goes_on(gated: WorkflowStack) -> None:
    """A denial is the agent's to deal with, as for every subagent: the call does not run, and the turn ends with its answer."""
    cards: JobApprovalCards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "c1", line="a")), answer("not sent"))
    cards.decision.set_result(BackgroundApprovalDecision("denied", "Not now"))

    assert await gated.result("@0", "agent", _PROMPT) == "not sent"

    assert (gated.counting_tool.lines, _node(gated).state) == ([], WorkflowNodeState.COMPLETED)


@pytest.mark.asyncio
async def test_failed_agent_turn_does_not_write_output_path(stack: WorkflowStack) -> None:
    """A failed workflow agent turn does not write its output_path redirect; only a completed turn does."""

    async def fail() -> None:
        msg = "synthetic model error"
        raise RuntimeError(msg)

    stack.child_script([Await(fail)], answer("final report"))
    req: dict[str, object] = {"prompt": "Report.", "output_path": "trial-review.txt"}

    with pytest.raises(NodeFailed) as failed:
        await stack.result("@0", "agent", req)

    assert failed.value.kind == "failed"
    assert list(stack.tmp_path.rglob("trial-review.txt")) == []
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id)

    assert await stack.result("@0", "agent", req) == "final report"
    written = list(stack.tmp_path.rglob("trial-review.txt"))
    assert len(written) == 1
    assert written[0].read_text() == "final report"


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{}, {"output_path": "   "}])
async def test_large_workflow_agent_answer_is_not_auto_saved_to_workspace(
    stack: WorkflowStack,
    extra: dict[str, object],
) -> None:
    """A large workflow agent answer stays in the workflow store and is not auto-saved to mindroom_tool_outputs."""
    text = "fictional report paragraph.\n" * 2500
    stack.child_script(answer(text, chunk=50_000))

    assert await stack.result("@0", "agent", {"prompt": "Generate a dummy report.", **extra}) == text
    assert list(stack.tmp_path.rglob("mindroom_tool_outputs")) == []


@pytest.mark.asyncio
async def test_agent_output_path_writes_exact_raw_answer(stack: WorkflowStack) -> None:
    """Workflow agent output_path holds only the raw answer the script receives, with no receipt or subagent ID."""
    text = '{"value": 17}\n'
    stack.child_script(
        calls(tool_call("append", "write", line="a"), content="Draft plan", metrics=usage(200, 10)),
        answer(text, usage(150, 7)),
    )

    result = await stack.result("@0", "agent", {"prompt": "Give JSON.", "output_path": "object.json"})

    (output,) = list(stack.tmp_path.rglob("object.json"))
    assert output.read_bytes() == text.encode()
    assert result == text
    [node] = json.loads(await stack.call("workflow_read", action="get", run_id=stack.run_id, nodes="all"))["nodes"]
    assert node["runtime"]["steps"] == 2
    assert node["runtime"]["ctx_peak_tokens"] == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(("with_tool", "expected_kind"), [(False, "failed"), (True, "indeterminate")])
async def test_agent_output_path_redirect_failure_fails_node(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_tool: bool,
    expected_kind: str,
) -> None:
    """A workflow agent whose output_path redirect fails does not report success and follows the replay rule."""
    env = {"MINDROOM_TOOL_OUTPUT_REDIRECT_MAX_BYTES": "100"}
    with workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=(), process_env=env) as stack:
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()
        try:
            turns = (
                [calls(tool_call("append", "c1", line="a")), answer("value " * 100)]
                if with_tool
                else [answer("value " * 100)]
            )
            stack.child_script(*turns)
            req: dict[str, object] = {"prompt": "Give data.", "output_path": "data.txt"}
            with pytest.raises(NodeFailed) as failed:
                await stack.result("@0", "agent", req)
            assert failed.value.kind == expected_kind
            assert "100 byte limit" in (stack.node_job("@0").result or "")
            assert "100 byte limit" in str(failed.value)
            assert list(tmp_path.rglob("data.txt")) == []
            if with_tool:
                await stack.end_attempt(ScriptRunState.FAILED)
                await stack.resume(stack.run_id)
                with pytest.raises(NodeFailed) as repeated:
                    await stack.result("@0", "agent", req)
                assert repeated.value.kind == "indeterminate"
                assert (_node(stack).generation, stack.counting_tool.lines) == (1, ["a"])
        finally:
            await stack.close()


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_minimal_agent_node_runs_through_bash_cli_without_membership_turn_id(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `minimal=True` workflow agent runs without `membership_turn_id`, offers only Bash, and calls CLI tools."""
    assert stack.context.membership_turn_id is None

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        owner = shell_cli_owner(stack.context.orchestrator.agent_cli_registry)  # type: ignore[union-attr]
        call_id = uuid4()
        await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                toolkit="workflow_peers",
                function="set_shared_state",
                arguments={"key": "from_minimal", "value": "ok"},
                call_id=call_id,
            ),
        )
        receipt = await settled_receipt(owner, str(call_id))
        assert receipt["status"] == "completed", json.dumps(receipt, default=str)
        return str(receipt["outcome"])

    install_scripted_shell(monkeypatch, run_shell_command)
    model = stack.child_script(
        calls(tool_call("bash", "b1", command="mindroom-agent tools call workflow_peers.set_shared_state")),
        answer("minimal-done"),
    )

    assert await stack.result("@0", "agent", _PROMPT | {"minimal": True}) == "minimal-done"

    assert offered_tools(model) == [["bash"], ["bash"]]
    assert delegation_child(stack.node_job("@0")).agent_mode == "minimal"
    assert peers.all_state(stack.store, stack.run_id) == {"from_minimal": "ok"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_interrupted_minimal_agent_node_continues_after_restart_without_membership_turn_id(
    stack: WorkflowStack,
) -> None:
    """An interrupted `minimal=True` workflow agent continues cleanly across a restart when `source_event_id` is None."""
    assert stack.context.membership_turn_id is None
    stack.continues = lambda job: job.kind == "delegation"
    request: dict[str, object] = _PROMPT | {"minimal": True}
    first = stack.child_script([Await(asyncio.Event().wait), *answer("never")])
    await stack.submit("@0", "agent", request)
    await stack.until(lambda: len(first.requests) == 1)
    before = stack.node_job("@0")
    assert before.source_event_id is None
    assert offered_tools(first) == [["bash"]]

    await stack.restart()
    continued = stack.child_script(answer("continued-minimal"))
    await stack.continue_agents()
    assert await stack.recover() == [stack.run_id]

    assert await stack.result("@0", "agent", request) == "continued-minimal"
    assert stack.node_job("@0").job_id == before.job_id
    assert delegation_child(stack.node_job("@0")).agent_mode == "minimal"
    assert offered_tools(continued) == [["bash"]]
    assert (_node(stack).generation, _node(stack).attempt) == (1, 2)
