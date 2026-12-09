"""Steering is a primary-owned, request-boundary update to one live workflow turn."""

# ruff: noqa: F811 - Imported pytest fixtures are injected by name.

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from functools import partial
from threading import Event
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest

from mindroom.custom_tools.delegate import DelegateTools
from mindroom.custom_tools.workflow import WorkflowTools
from mindroom.custom_tools.workflow_peers import WorkflowPeerTools
from mindroom.delegation import continuation, execution, steering
from mindroom.delegation.background import delegation_child
from mindroom.delegation.recovery import read_child_run
from mindroom.delegation.sessions import load_subagent
from mindroom.delegation.steering import MAX_PENDING_STEERS, MAX_STEERING_CHARS, STEERING_UNAVAILABLE
from mindroom.event_journal.approval_calls import BackgroundApprovalDecision
from mindroom.history.summary_message import is_compaction_summary
from mindroom.llm.errors import ContextWindowExceeded
from mindroom.redaction import REDACTED
from mindroom.tool_jobs.runtime import BackgroundOutcome, JobSpec
from mindroom.tool_system.runtime_context import detached_tool_scope, tool_runtime_context
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.workflow_runs import agent_nodes, peer_delivery
from mindroom.workflow_runs.replay import CALLING_NODE
from mindroom.workflow_runs.store import WorkflowRunNotFoundError, WorkflowRunStore, WorkflowRunStoreError
from tests.fakes.scripted_model import Await, answer, calls, tool_call, usage
from tests.minimal_agent_fixtures import agent_cli_api  # noqa: F401 - pytest fixture
from tests.test_k8s_sandbox_subagents_and_workflows import (
    _enable_sandbox_on_stack,
    _idle_cleanup,  # noqa: F401 - pytest fixture
)
from tests.test_workflow_agent_restart import gated, stack  # noqa: F401 - pytest fixtures
from tests.test_workflow_child_questions import _answer_open, _open_ask_nodes
from tests.test_workflow_peers import _delivered_mail, _enable_compaction, _unread_texts
from tests.workflow_helpers import NodeFailed

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.llm.provider import ModelRequest
    from tests.fakes.scripted_model import ScriptStep
    from tests.workflow_helpers import WorkflowStack

_PROMPT = {"prompt": "Review the draft"}
_SCHEMA = {"type": "object", "required": ["color"]}
_DRAFT = '{"color": "blue"}'
_REVISION = '{"color": "green"}'


async def _steer(stack: WorkflowStack, node_id: str = "n1", message: str = "Use green") -> dict[str, Any]:
    with tool_runtime_context(stack.context):
        return json.loads(
            await WorkflowTools().workflow_write(action="steer", run_id=stack.run_id, node_id=node_id, message=message),
        )


def _held(release: asyncio.Event, text: str = _DRAFT) -> list[ScriptStep]:
    first, *rest = answer(text)
    return [first, Await(release.wait), *rest]


def _notes(request: ModelRequest) -> list[str]:
    return [message.get_content_string() for message in request.messages if message.meta.parent_steering]


@pytest.mark.asyncio
@pytest.mark.parametrize("variant", ["unnamed", "named", "spawn", "minimal", "narrowed", "sandbox"])
@pytest.mark.usefixtures("agent_cli_api")
async def test_live_workflow_turn_revises_structured_answer(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
) -> None:
    """The model sees the redacted update after its draft, regardless of its offered tools."""
    release = asyncio.Event()
    model = stack.child_script(_held(release), answer(_REVISION))
    args: dict[str, object] = {**_PROMPT, "schema": _SCHEMA}
    meta = {}
    key, kind = "@0", "agent"
    if variant == "spawn":
        session = {"name": "editor"}
        meta = {"name": "editor"}
        await stack.result("@0", "session", session, meta)
        key, kind, args = "@1", "turn", {"session": "@0", "turn": 1, "message": "Review", "schema": _SCHEMA}
    elif variant == "named":
        meta = {"name": "editor"}
        args["name"] = "editor"
    elif variant == "minimal":
        args["minimal"] = True
    elif variant == "narrowed":
        args.update(system="Edit the report", tools=[])
    elif variant == "sandbox":
        _enable_sandbox_on_stack(stack)
        monkeypatch.setattr(agent_nodes, "schedule_subagent_worker_retirement", lambda *_args: None)
        args["sandbox"] = True

    node = await stack.submit(key, kind, args, meta)
    await stack.until(lambda: len(model.requests) == 1)
    sample = "mrcli_" + "x" * 32
    try:
        if variant == "spawn":
            with pytest.raises(WorkflowRunStoreError, match="active turn node"):
                await _steer(stack, "n1")
        receipt = await _steer(stack, node.id, f"Use green\n{sample}")
        note = receipt.pop("note")
        assert note.startswith("Delivery is at the next model request.")
        assert "queued in memory" in note
        assert "audited on orderly settlement or shutdown" in note
        assert receipt == {
            "status": "queued",
            "run_id": stack.run_id,
            "node_id": node.id,
            "generation": 1,
            "seq": 1,
            "pending_count": 1,
            "child_status": "running",
        }
        assert stack.store.log(stack.run_id)[-1] == f"Steering queued for {node.id} (seq {receipt['seq']})."
        if variant == "unnamed":
            context = stack.context
            direct = DelegateTools(
                context.agent_name,
                context.runtime_paths,
                context.config,
                stack.tmp_path,
                context.execution_identity,
                calls_as_jobs=True,
            )
            with tool_runtime_context(context):
                assert (
                    await direct.steer_subagent(delegation_child(stack.node_job(key)).subagent_id, "No")
                    == STEERING_UNAVAILABLE
                )
    finally:
        release.set()
    assert await stack.result(key, kind, args, meta) == {"color": "green"}
    first, revised = model.requests
    assert not _notes(first)
    assert _notes(revised) == [f"[PARENT STEERING UPDATE from watcher]\nUse green\n{REDACTED}"]
    with pytest.raises(WorkflowRunStoreError, match="not live; nothing was queued"):
        await _steer(stack, node.id)


@pytest.mark.asyncio
async def test_model_steering_call_stays_inline_with_zero_wait_budget(stack: WorkflowStack) -> None:
    """Job admission returns the steering receipt, not a job handle, even with a zero wait budget."""
    release = asyncio.Event()
    model = stack.child_script(_held(release), answer(_REVISION))
    await stack.submit("@0", "agent", _PROMPT)
    await stack.until(lambda: len(model.requests) == 1)
    try:
        before = {job.job_id for job in stack.jobs.retained_jobs()}
        receipt = json.loads(
            await stack.call(
                "workflow_write",
                action="steer",
                run_id=stack.run_id,
                node_id="n1",
                message="Use green",
                background_after=0,
            ),
        )
        assert receipt["status"] == "queued"
        assert receipt["seq"] == 1
        assert {job.job_id for job in stack.jobs.retained_jobs()} == before
    finally:
        release.set()
    await stack.result("@0", "agent", _PROMPT)
    assert "Use green" in _notes(model.requests[1])[0]


@pytest.mark.asyncio
async def test_peer_mail_still_continues_with_an_empty_steering_mailbox(stack: WorkflowStack) -> None:
    """Peer mail can extend an otherwise finished workflow turn, which the parent can then steer."""
    first, second = asyncio.Event(), asyncio.Event()
    model = stack.child_script(_held(first), _held(second, '{"color": "yellow"}'), answer(_REVISION))
    args, meta = _PROMPT | {"name": "editor", "schema": _SCHEMA}, {"name": "editor"}
    await stack.submit("@0", "agent", args, meta)
    await stack.until(lambda: len(model.requests) == 1)
    try:
        await stack.result("@1", "send", {"to": "editor", "text": "Try yellow"})
        first.set()
        await stack.until(lambda: len(model.requests) == 2)
        assert _delivered_mail(model.requests[1]) == ["Try yellow"]
        assert not _notes(model.requests[1])
        assert (await _steer(stack))["status"] == "queued"
    finally:
        first.set()
        second.set()
    assert await stack.result("@0", "agent", args, meta) == {"color": "green"}
    assert len(model.requests) == 3
    assert "Use green" in _notes(model.requests[2])[0]


def _audited_deliveries(stack: WorkflowStack) -> list[bool]:
    (audit,) = stack.context.runtime_paths.storage_root.glob(
        "agents/watcher/workspace/.mindroom/delegations/*/*/events.jsonl",
    )
    events = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()]
    return [event["data"]["delivered"] for event in events if event["kind"] == "parent_steering"]


@pytest.mark.asyncio
async def test_cancel_after_steered_reply_starts_preserves_delivery_audit(stack: WorkflowStack) -> None:
    """Only the note in the committed streaming request was delivered when cancellation ends the turn."""
    release, responding = asyncio.Event(), asyncio.Event()

    async def hold_after_delta() -> None:
        responding.set()
        await asyncio.Event().wait()

    delta, *_ = answer(_REVISION)
    model = stack.child_script(_held(release), [delta, Await(hold_after_delta)])
    await stack.submit("@0", "agent", _PROMPT)
    await stack.until(lambda: len(model.requests) == 1)
    try:
        await _steer(stack)
    finally:
        release.set()
    await asyncio.wait_for(responding.wait(), 10)
    assert _notes(model.requests[1]) == ["[PARENT STEERING UPDATE from watcher]\nUse green"]
    await _steer(stack, message="Arrived during the revision")
    await stack.engine.cancel(stack.run_id, reason="Stop the review")
    assert _audited_deliveries(stack) == [True, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_fits", [True, False])
async def test_steering_does_not_depend_on_peer_mail_fitting(stack: WorkflowStack, *, retry_fits: bool) -> None:
    """When mail and steering arrive together, rejection of the optional mail must not discard the steer."""

    async def reject_input() -> None:
        msg = "The request exceeds the provider's context window"
        raise ContextWindowExceeded(msg, provider="scripted", status_code=400)

    release = asyncio.Event()
    # A provider may return only a terminal event; that also acknowledges the steer when it answers.
    accepted = answer(_REVISION)[-1:]
    model = stack.child_script(_held(release), [Await(reject_input)], accepted if retry_fits else [Await(reject_input)])
    args, meta = _PROMPT | {"name": "editor", "schema": _SCHEMA}, {"name": "editor"}
    await stack.submit("@0", "agent", args, meta)
    await stack.until(lambda: len(model.requests) == 1)
    try:
        await stack.result("@1", "send", {"to": "editor", "text": "Try yellow"})
        await _steer(stack)
    finally:
        release.set()
    if retry_fits:
        assert await stack.result("@0", "agent", args, meta) == {"color": "green"}
    else:
        with pytest.raises(NodeFailed):
            await stack.result("@0", "agent", args, meta)
    _, rejected, retry = model.requests
    assert _delivered_mail(rejected) == ["Try yellow"]
    assert not _delivered_mail(retry)
    assert _notes(retry) == _notes(rejected) == ["[PARENT STEERING UPDATE from watcher]\nUse green"]
    assert _unread_texts(stack, "@0", "editor") == ["Try yellow"]
    assert _audited_deliveries(stack) == [retry_fits]


@pytest.mark.asyncio
async def test_steering_revises_structured_draft_that_came_with_a_tool_call(stack: WorkflowStack) -> None:
    """The tool-result request receives the steer without needing a text-only continuation."""
    release = asyncio.Event()
    stack.counting_tool.after_effect = release.wait
    draft = f"```json\n{_DRAFT}\n```"
    model = stack.child_script(calls(tool_call("append", "check", line="checked"), content=draft), answer(_REVISION))
    args = _PROMPT | {"schema": _SCHEMA}
    await stack.submit("@0", "agent", args)
    try:
        await stack.until(lambda: stack.counting_tool.lines == ["checked"])
        assert len(model.requests) == 1
        assert (await _steer(stack))["status"] == "queued"
    finally:
        release.set()
    result = await stack.result("@0", "agent", args)
    _, revision = model.requests
    assert _notes(revision) == ["[PARENT STEERING UPDATE from watcher]\nUse green"]
    assert _audited_deliveries(stack) == [True]
    assert result == {"color": "green"}


@pytest.mark.asyncio
@pytest.mark.parametrize("revision", [None, _REVISION])
async def test_steering_keeps_latest_structured_answer_after_compaction_and_terminal_tool(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    revision: str | None,
) -> None:
    """The last accepted JSON survives a fold even without automatic peer-mail hooks."""
    _enable_compaction(stack, monkeypatch)
    monkeypatch.setattr(peer_delivery, "_offered_peer_reader", lambda _build: None)

    async def get_shared_state(_self: WorkflowPeerTools) -> ToolOutcome:
        return ToolOutcome(content="Stopped", stop_after_call=True)

    monkeypatch.setattr(WorkflowPeerTools, "get_shared_state", get_shared_state)
    release = asyncio.Event()
    model = stack.child_script(
        _held(release),
        calls(tool_call("list_peers", "check")),
        calls(tool_call("list_peers", "recheck"), content=revision, metrics=usage(4_500, 10)),
        calls(tool_call("get_shared_state", "stop")),
    )
    args = _PROMPT | {"schema": _SCHEMA}
    await stack.submit("@0", "agent", args)
    await stack.until(lambda: len(model.requests) == 1)
    try:
        await _steer(stack)
    finally:
        release.set()
    result = await stack.result("@0", "agent", args)
    _, continuation, _, compacted = model.requests
    assert "Use green" in _notes(continuation)[0]
    assert any(is_compaction_summary(message) for message in compacted.messages)
    assert not any(message.get_content_string() in (_DRAFT, _REVISION) for message in compacted.messages)
    assert result == {"color": "green" if revision else "blue"}


@pytest.mark.asyncio
async def test_undelivered_steering_is_audited_without_editing_raw_result(stack: WorkflowStack) -> None:
    """A cap leaves admitted notes unread without adding plain-text commentary to JSON."""
    stack.context.config.agents["watcher"].max_model_calls_per_turn = 1
    release = asyncio.Event()
    model = stack.child_script(_held(release))
    await stack.submit("@0", "agent", _PROMPT)
    await stack.until(lambda: len(model.requests) == 1)
    try:
        for seq in range(1, MAX_PENDING_STEERS + 1):
            receipt = await _steer(stack)
            assert receipt["seq"] == receipt["pending_count"] == seq
        with pytest.raises(WorkflowRunStoreError, match="pending steering messages"):
            await _steer(stack)
    finally:
        release.set()
    assert await stack.result("@0", "agent", _PROMPT) == _DRAFT
    job = stack.node_job("@0")
    child = await load_subagent(
        delegation_child(job).subagent_id,
        owner=job.owner,
        config=stack.context.config,
        runtime_paths=stack.context.runtime_paths,
        depth=job.depth,
    )
    assert child.result == _DRAFT
    assert _audited_deliveries(stack) == [False] * MAX_PENDING_STEERS
    assert all("Use green" not in line for line in stack.store.log(stack.run_id))


@pytest.mark.asyncio
async def test_workflow_steering_waits_for_approval(gated: WorkflowStack) -> None:
    """Queuing does not approve a pending tool, and the note arrives once the tool returns."""
    cards = gated.cards  # type: ignore[attr-defined]
    model = gated.child_script(calls(tool_call("append", "c1", line="a")), answer("done"))
    await gated.submit("@0", "agent", _PROMPT)
    await asyncio.wait_for(cards.posted.wait(), 10)
    receipt = await _steer(gated)
    assert (receipt["status"], receipt["child_status"]) == ("queued", "awaiting_approval")
    assert 'workflow_write(action="cancel")' in receipt["note"]
    assert 'job(action="cancel")' not in receipt["note"]
    assert not gated.counting_tool.lines
    assert len(model.requests) == 1
    cards.decision.set_result(BackgroundApprovalDecision("approved", None))
    assert await gated.result("@0", "agent", _PROMPT) == "done"
    assert gated.counting_tool.lines == ["a"]
    assert "Use green" in _notes(model.requests[1])[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("peer_mail", [False, True], ids=["folded-before-pause", "peer-mail-before-pause"])
async def test_structured_answer_survives_steering_after_approval(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    peer_mail: bool,
) -> None:
    """Use the carried draft or its steered revision when a terminal tool leaves no model text in the replay."""
    _enable_compaction(gated, monkeypatch)

    async def get_shared_state(_self: WorkflowPeerTools) -> ToolOutcome:
        return ToolOutcome(content="Stopped", stop_after_call=True)

    async def send_mail() -> None:
        await gated.result("@1", "send", {"to": "editor", "text": "Review the draft"})

    monkeypatch.setattr(WorkflowPeerTools, "get_shared_state", get_shared_state)
    pause = calls(tool_call("append", "approve", line="checked"))
    if peer_mail:
        before = [[Await(send_mail), *answer(_DRAFT)], pause]
        after = [
            calls(tool_call("list_peers", "revise"), content=_REVISION),
            calls(tool_call("list_peers", "check"), metrics=usage(4_500, 10)),
        ]
    else:
        before = [
            calls(tool_call("list_peers", "draft"), content=_DRAFT),
            calls(tool_call("list_peers", "check"), metrics=usage(4_500, 10)),
            pause,
        ]
        after = []
    model = gated.child_script(*before, *after, calls(tool_call("get_shared_state", "stop")))
    args, meta = _PROMPT | {"name": "editor", "schema": _SCHEMA}, {"name": "editor"}
    await gated.submit("@0", "agent", args, meta)
    cards = gated.cards  # type: ignore[attr-defined]
    await asyncio.wait_for(cards.posted.wait(), 10)
    if peer_mail:
        assert _delivered_mail(model.requests[1]) == ["Review the draft"]
    else:
        assert any(is_compaction_summary(message) for message in model.requests[-1].messages)
        context = gated.context
        child = delegation_child(gated.node_job("@0"))
        paused = await read_child_run(child, context.config, context.runtime_paths)
        assert paused is not None
        assert paused.content == _DRAFT
        assert not any(message.get_content_string() == _DRAFT for message in paused.messages)

    monkeypatch.setattr(peer_delivery, "_offered_peer_reader", lambda _build: None)
    assert (await _steer(gated))["child_status"] == "awaiting_approval"
    cards.decision.set_result(BackgroundApprovalDecision("approved", None))
    result = await gated.result("@0", "agent", args, meta)
    resumed, terminal = model.requests[len(before)], model.requests[-1]
    assert "Use green" in _notes(resumed)[0]
    if peer_mail:
        assert any(is_compaction_summary(message) for message in terminal.messages)
    assert not any(message.get_content_string() in (_DRAFT, _REVISION) for message in terminal.messages)
    assert len(model.requests) == len(before) + len(after) + 1
    assert result == {"color": "green" if peer_mail else "blue"}


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["graceful", "kill"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_steering_sequence_and_limit_survive_approval_recovery(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cancel: bool,
    stop: str,
) -> None:
    """A fresh mailbox for the same approval-paused turn preserves its cumulative count but not its notes."""
    monkeypatch.setattr(steering, "MAX_TOTAL_STEERS_PER_TURN", 2)
    cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "c1", line="a")))
    await gated.submit("@0", "agent", _PROMPT)
    await asyncio.wait_for(cards.posted.wait(), 10)
    before = gated.node_job("@0")
    if stop == "graceful":
        save_adapter = gated.jobs.save_adapter

        async def fail_first_steering_save(job_id: str, **changes: object) -> None:
            if steering.WORKFLOW_STEERING_SEQ_KEY in changes:
                monkeypatch.setattr(gated.jobs, "save_adapter", save_adapter)
                raise OSError
            await save_adapter(job_id, **changes)

        monkeypatch.setattr(gated.jobs, "save_adapter", fail_first_steering_save)
    assert (await _steer(gated, message="Before restart"))["seq"] == 1

    await (gated.restart() if stop == "graceful" else gated.kill())
    prior = [False] if stop == "graceful" else []
    assert _audited_deliveries(gated) == prior
    assert gated.node_job("@0").adapter.get(steering.WORKFLOW_STEERING_SEQ_KEY) == (None if stop == "graceful" else 1)
    cards.journal = gated.jobs.journal
    cards.posted.clear()
    model = gated.child_script(answer("done"))
    await gated.continue_agents()
    assert await gated.recover() == [gated.run_id]
    await asyncio.wait_for(cards.posted.wait(), 10)
    after = gated.node_job("@0")
    assert after.job_id == before.job_id
    assert delegation_child(after).delegation_id == delegation_child(before).delegation_id
    receipt = await _steer(gated, message="After restart")
    assert (receipt["seq"], receipt["pending_count"]) == (2, 1)
    with pytest.raises(WorkflowRunStoreError, match="this turn reached the limit"):
        await _steer(gated)
    if cancel:
        await gated.engine.cancel(gated.run_id, reason="Do not approve the tool")
        assert not model.requests
    else:
        cards.decision.set_result(BackgroundApprovalDecision("approved", None))
        assert await gated.result("@0", "agent", _PROMPT) == "done"
        assert _notes(model.requests[0]) == ["[PARENT STEERING UPDATE from watcher]\nAfter restart"]
    assert _audited_deliveries(gated) == [*prior, not cancel]


@pytest.mark.asyncio
async def test_approval_resume_survives_audit_error(gated: WorkflowStack, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unreadable sequence disables steering, not approval recovery."""
    cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "c1", line="a")))
    await gated.submit("@0", "agent", _PROMPT)
    await asyncio.wait_for(cards.posted.wait(), 10)
    await gated.restart()
    cards.journal = gated.jobs.journal
    cards.posted.clear()
    gated.child_script(answer("done"))
    monkeypatch.setattr(execution, "last_audited_steering_seq", AsyncMock(side_effect=OSError("Audit unavailable")))
    await gated.continue_agents()
    assert await gated.recover() == [gated.run_id]
    await gated.until(lambda: cards.posted.is_set() or gated.node_job("@0").status == "failed")
    job = gated.node_job("@0")
    assert cards.posted.is_set(), job.result
    with pytest.raises(WorkflowRunStoreError, match="not live; nothing was queued"):
        await _steer(gated)
    find_direct = partial(steering.find_owned_steering_channel, owner=job.owner, caller_depth=job.depth - 1)
    assert find_direct(gated.context.runtime_paths.storage_root, delegation_child(job).subagent_id) is None
    cards.decision.set_result(BackgroundApprovalDecision("approved", None))
    assert await gated.result("@0", "agent", _PROMPT) == "done"
    assert gated.counting_tool.lines == ["a"]


@pytest.mark.asyncio
async def test_workflow_steering_does_not_answer_ask_user(stack: WorkflowStack) -> None:
    """The human's answer stays the tool result even if a steering note looks like an option."""
    stack.show()
    model = stack.child_script(
        calls(tool_call("ask_user", "q1", question="Which branch?", options=["main", "dev"])),
        answer("done"),
    )
    await stack.submit("@0", "agent", _PROMPT)
    await stack.until(lambda: bool(_open_ask_nodes(stack)))
    receipt = await _steer(stack, message="dev")
    assert receipt["status"] == "queued"
    assert "answer an open ask_user prompt" in receipt["note"]
    assert _open_ask_nodes(stack)
    assert len(model.requests) == 1
    assert await _answer_open(stack, option="main") == "accepted"
    assert await stack.result("@0", "agent", _PROMPT) == "done"
    request = model.requests[1]
    assert "dev" in _notes(request)[0]
    assert [message.get_content_string() for message in request.messages if message.role == "tool"] == ["main"]


@pytest.mark.asyncio
async def test_steering_requires_exact_owner_and_live_grant(stack: WorkflowStack) -> None:
    """None of the refused calls may use even one position in the mailbox."""
    release = asyncio.Event()
    model = stack.child_script(_held(release), answer("done"))
    await stack.submit("@0", "agent", _PROMPT)
    await stack.until(lambda: len(model.requests) == 1)
    context = stack.context
    steer = partial(WorkflowTools().workflow_write, action="steer", run_id=stack.run_id, node_id="n1")
    try:
        for mismatch in (
            replace(context, requester_id="@someone:example.test"),
            replace(context, agent_name="other"),
            replace(context, transport_agent_name="team"),
            *(
                replace(context, target=replace(context.target, **change))
                for change in (
                    {"room_id": "!other:example.test"},
                    {"resolved_thread_id": "$other"},
                    {"session_id": "other"},
                )
            ),
        ):
            with tool_runtime_context(mismatch), pytest.raises(WorkflowRunNotFoundError):
                await steer(message="No")
        with (
            detached_tool_scope(replace(context.execution_identity, channel="headless")),
            pytest.raises(WorkflowRunStoreError, match="room context"),
        ):
            await steer(message="No")
        token = CALLING_NODE.set((stack.run_id, "@1", 1))
        try:
            with pytest.raises(WorkflowRunNotFoundError):
                await _steer(stack, message="In run")
        finally:
            CALLING_NODE.reset(token)
        stack.access = "revoked"
        with pytest.raises(WorkflowRunStoreError, match="access"):
            await _steer(stack)
        stack.access = None
        live = context.config.model_copy(deep=True)
        with tool_runtime_context(replace(context, config_provider=lambda: live)):
            tools, live.agents["watcher"].tools = live.agents["watcher"].tools, []
            with pytest.raises(WorkflowRunStoreError, match="allowed target"):
                await steer(message="Revoked")
            live.agents["watcher"].tools = tools
            live.agents["watcher"].worker_scope = "user_agent"
            with pytest.raises(WorkflowRunStoreError, match="storage scope changed"):
                await steer(message="Moved")
        for message, error in ((" ", "required"), ("x" * (MAX_STEERING_CHARS + 1), "exceeds")):
            with pytest.raises(WorkflowRunStoreError, match=error):
                await _steer(stack, message=message)
        with tool_runtime_context(replace(context, target=replace(context.target, source_thread_id=None))):
            receipt = json.loads(await steer(message="Valid update"))
        assert receipt["seq"] == 1
    finally:
        release.set()
    assert (await stack.result("@0", "agent", _PROMPT)).endswith("done")
    assert _notes(model.requests[1]) == ["[PARENT STEERING UPDATE from watcher]\nValid update"]


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True])
async def test_unread_steering_does_not_survive_retry_or_restart(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    restart: bool,
) -> None:
    """Fresh steering can reach the replacement even when workflow replay overlaps child recovery."""
    old_turns = [calls(tool_call("append", "c1", line="a"))] if restart else []
    old_model = stack.child_script(*old_turns, _held(asyncio.Event()))
    await stack.submit("@0", "agent", _PROMPT)
    await stack.until(lambda: len(old_model.requests) == len(old_turns) + 1)
    before = stack.node_job("@0")
    old = await _steer(stack, message="Stale update")
    if restart:
        await stack.restart()
    else:
        await stack.engine.cancel(stack.run_id, reason="Retry the child")
    with pytest.raises(WorkflowRunStoreError, match="nothing was queued"):
        await _steer(stack)
    release = asyncio.Event()
    model = stack.child_script(_held(release, "recovered"), answer("new"))
    try:
        if restart:
            binding, replayed = Event(), Event()

            def hold_binding[**P](bind: Callable[P, bool]) -> Callable[P, bool]:
                def bind_after_replay(*args: P.args, **kwargs: P.kwargs) -> bool:
                    binding.set()
                    assert replayed.wait(10)
                    return bind(*args, **kwargs)

                return bind_after_replay

            monkeypatch.setattr(
                WorkflowRunStore,
                "bind_recovered_child_turn",
                hold_binding(WorkflowRunStore.bind_recovered_child_turn),
            )
            await stack.continue_agents()
            try:
                await stack.until(binding.is_set)
                epoch = stack.store.get_run(stack.run_id).epoch
                assert await stack.recover() == [stack.run_id]
                assert stack.store.get_run(stack.run_id).epoch > epoch
            finally:
                replayed.set()
        else:
            await stack.resume(stack.run_id)
            await stack.submit("@0", "agent", _PROMPT)
        await stack.until(lambda: len(model.requests) == 1)
        after = stack.node_job("@0")
        assert (after.job_id == before.job_id) is restart
        assert delegation_child(after).delegation_id != delegation_child(before).delegation_id
        new = await _steer(stack, message="Fresh update")
        assert new["seq"] == old["seq"] == 1
        assert new["generation"] == old["generation"] + (not restart)
    finally:
        release.set()
    assert (await stack.result("@0", "agent", _PROMPT)).endswith("new")
    assert stack.counting_tool.lines == (["a"] if restart else [])
    first, revised = model.requests
    assert not _notes(first)
    assert _notes(revised) == ["[PARENT STEERING UPDATE from watcher]\nFresh update"]


@pytest.mark.asyncio
async def test_stop_during_bind_cancels_recovered_turn(stack: WorkflowStack, monkeypatch: pytest.MonkeyPatch) -> None:
    """Even a successful bind cannot start a child once the run is stopping."""
    model = stack.child_script(_held(asyncio.Event()))
    await stack.submit("@0", "agent", _PROMPT)
    await stack.until(lambda: bool(model.requests))
    job = stack.node_job("@0")
    loop, state = asyncio.get_running_loop(), stack.engine._state(stack.run_id)

    def bind(*_args: object, **_kwargs: object) -> bool:
        loop.call_soon_threadsafe(monkeypatch.setattr, state, "stopping", True)
        return True

    monkeypatch.setattr(stack.store, "bind_recovered_child_turn", bind)
    operation = AsyncMock(return_value=BackgroundOutcome("completed"))
    spec = JobSpec(tool_name=job.tool_name, adapter={}, operation=operation)
    recovered = continuation._bind_recovered_turn(spec, stack.engine, job, delegation_child(job))
    assert await recovered.operation() == BackgroundOutcome("cancelled", "The workflow run is stopping.")
    operation.assert_not_awaited()
