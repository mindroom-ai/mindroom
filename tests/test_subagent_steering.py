"""The parent's steering reaches only its live managed child, at model boundaries."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from mindroom import ai
from mindroom.approval import manager as approval_manager
from mindroom.config.models import CompactionConfig, ModelConfig
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation import execution, lifecycle
from mindroom.delegation.audit import open_child_audit
from mindroom.delegation.background import delegation_child
from mindroom.delegation.lifecycle import observe_child_event
from mindroom.delegation.sessions import reserve_subagent_turn
from mindroom.delegation.steering import STEERING_UNAVAILABLE, steering_channel
from mindroom.event_journal.approval_calls import BackgroundApprovalDecision
from mindroom.history.conversation_text import utterances
from mindroom.history.interrupted_replay import _is_turn_input
from mindroom.history.mid_turn_compaction import _current_prompt
from mindroom.history.summary_message import is_compaction_summary
from mindroom.hooks.decorators import hook
from mindroom.llm.events import RunFinished
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message, is_parent_steering_message
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.tool_jobs.execution import wait_mode
from mindroom.tool_jobs.execution_authority import JobTool
from mindroom.tool_jobs.results import read_result_payload
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.toolkits import adapt_toolkit
from tests.delegation_helpers import registered_report_tool, turn_tool_context
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.fakes.summary_model import formatted_summary, summary_model
from tests.scripted_agent_helpers import PROBE_TOOL, registered_probe_tools
from tests.support.plugins import publish_hook_plugin
from tests.support.turn_mocks import install_model_providers
from tests.test_background_subagent_behavior import _IDENTITY, _Conversation
from tests.tool_job_helpers import JOB_TEST_TIMEOUT, JobApprovalCards, answer_of, delegating_config, wait_for_status

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.delegation.audit import ChildAudit
    from mindroom.delegation.state import DelegationChild
    from mindroom.hooks.context import AfterAnswerContext
    from mindroom.llm.events import RunEvent
    from mindroom.llm.provider import ModelProvider
    from mindroom.memory.functions import MemoryPromptParts
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.turn_model import TurnModel


async def _start(conversation: _Conversation, agent_name: str = "code") -> tuple[str, str]:
    call = tool_call("run_subagent", "start", title="Report", task="Report", agent_name=agent_name, background_after=0)
    run = await conversation.reply(calls(call), answer("Parent free"))
    handle, _ = json.JSONDecoder().raw_decode(str(answer_of(run, "start").content))
    return handle["job_id"], handle["subagent_id"]


async def _steer(conversation: _Conversation, subagent_id: str, message: str) -> str:
    run = await conversation.reply(
        calls(tool_call("steer_subagent", "steer", subagent_id=subagent_id, message=message)),
        answer("Parent steered"),
    )
    return str(answer_of(run, "steer").content)


def _child_model(conversation: _Conversation) -> ScriptedModel:
    model = conversation.agents.models["code"]
    assert isinstance(model, ScriptedModel)
    return model


def _audit_events(root: Path) -> list[dict[str, Any]]:
    (path,) = root.glob("agents/code/workspace/.mindroom/delegations/*/*/events.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.asyncio
async def test_start_slots_queue_live_children(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Queued jobs can be steered or stopped, and memory recall leaves room for more starts."""
    waiting: asyncio.Queue[str] = asyncio.Queue()
    starting: asyncio.Queue[str] = asyncio.Queue()
    recalling: asyncio.Queue[None] = asyncio.Queue()
    release_starts, release_memory = asyncio.Event(), asyncio.Event()
    run_child, prepare_memory = execution._run_child, ai._prepare_turn_memory

    async def enter_attempt(child: DelegationChild, **kwargs: Any) -> execution._ChildOutcome:  # noqa: ANN401 - Forward the real attempt arguments.
        waiting.put_nowait(child.subagent_id)
        return await run_child(child, **kwargs)

    async def hold_start(child: DelegationChild, **kwargs: Any) -> ChildAudit:  # noqa: ANN401 - Forward the real audit arguments.
        starting.put_nowait(child.subagent_id)
        await release_starts.wait()
        return await open_child_audit(child, **kwargs)

    async def hold_memory(ctx: ResponseTurnContext, *args: Any) -> MemoryPromptParts:  # noqa: ANN401 - Forward the real memory arguments.
        recalling.put_nowait(None)
        await release_memory.wait()
        return await prepare_memory(ctx, *args)

    monkeypatch.setattr(ai, "_prepare_turn_memory", hold_memory)
    monkeypatch.setattr(execution, "_run_child", enter_attempt)
    monkeypatch.setattr(lifecycle, "open_child_audit", hold_start)
    conversation = _Conversation(tmp_path, monkeypatch, config=delegating_config())
    await conversation.open(*(answer("Done") for _ in range(7)))
    try:
        async with asyncio.timeout(JOB_TEST_TIMEOUT):
            jobs = dict([await _start(conversation) for _ in range(7)])
            arrived = [await waiting.get() for _ in jobs]
            assert {await starting.get() for _ in range(4)} == set(arrived[:4])
            assert starting.empty()
            by_child = {child: job for job, child in jobs.items()}
            stopped, steered, last = arrived[4:]
            assert (await conversation.job(by_child[steered])).status == "running"
            note = "Include the queued note"
            assert json.loads(await _steer(conversation, steered, note))["status"] == "queued"
            await conversation.runtime.cancel(by_child[stopped], owner=_IDENTITY, depth=0, drain=True)
            assert (await conversation.job(by_child[stopped])).status == "cancelled"
            assert starting.empty()

            release_starts.set()
            assert [await starting.get(), await starting.get()] == [steered, last]
            for _ in range(6):
                await recalling.get()
            extra_job, extra_child = await _start(conversation)
            assert await starting.get() == extra_child
            await recalling.get()
            release_memory.set()
            for job_id in (*jobs, extra_job):
                if job_id != by_child[stopped]:
                    await wait_for_status(conversation.runtime, job_id, "completed")
            notes = [
                message.content
                for request in _child_model(conversation).requests
                for message in request.messages
                if is_parent_steering_message(message)
            ]
            assert notes == [f"[PARENT STEERING UPDATE from leader]\n{note}"]
    finally:
        release_starts.set()
        release_memory.set()
        await conversation.close()


@pytest.mark.asyncio
async def test_failed_setup_returns_start_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Subagents whose setup fails while they hold the start slots leave them to the next one."""
    resolve = ai._turn_model_and_provider
    failures = 0

    async def fail_setup(ctx: ResponseTurnContext, *args: Any) -> tuple[TurnModel, ModelProvider, AgentBuild | None]:  # noqa: ANN401 - Forward the real setup arguments.
        nonlocal failures
        if ctx.entity_label == "code" and failures < 4:
            failures += 1
            msg = "Cannot set up child"
            raise RuntimeError(msg)
        return await resolve(ctx, *args)

    monkeypatch.setattr(ai, "_turn_model_and_provider", fail_setup)
    conversation = _Conversation(tmp_path, monkeypatch, config=delegating_config())
    await conversation.open(answer("Done"))
    try:
        async with asyncio.timeout(JOB_TEST_TIMEOUT):
            for _ in range(4):
                job, _ = await _start(conversation)
                await wait_for_status(conversation.runtime, job, "failed")
            job, _ = await _start(conversation)
            await wait_for_status(conversation.runtime, job, "completed")
            assert len(_child_model(conversation).requests) == 1
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_steer_during_tool_batch_appends_after_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Another parent turn can enqueue twice while the child is blocked in a tool, without a new job."""
    release = asyncio.Event()
    conversation = _Conversation(tmp_path, monkeypatch, config=delegating_config(child_tools=[PROBE_TOOL]))
    with registered_probe_tools() as probe:

        async def slow_tool(_cls: type) -> str:
            probe.running.set()
            await release.wait()
            return "Partial report"

        monkeypatch.setattr(probe, "_keep_running", classmethod(slow_tool))
        await conversation.open(calls(tool_call("run_shell_command", "slow", cmd="report")), answer("Revised"))
        try:
            job_id, subagent_id = await _start(conversation)
            await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
            for seq, (handle, note) in enumerate(
                [(subagent_id, "Add summary"), (subagent_id[:8], "Authorization: Bearer secret-token-123")],
                1,
            ):
                assert json.loads(await _steer(conversation, handle, note)) == {
                    "status": "queued",
                    "subagent_id": subagent_id,
                    "seq": seq,
                    "pending_count": seq,
                    "child_status": "running",
                }
            (job,) = conversation.runtime.retained_jobs()
            assert job.job_id == job_id
            release.set()
            await wait_for_status(conversation.runtime, job_id, "completed")
            first, second = _child_model(conversation).requests
            assert second.messages[: len(first.messages)] == first.messages
            tool_result, steer = second.messages[-2:]
            assert (tool_result.role, tool_result.content) == ("tool", "Partial report")
            assert is_parent_steering_message(steer)
            assert str(steer.content).startswith("[PARENT STEERING UPDATE from leader]\nAdd summary\n\n")
            assert "secret-token-123" not in str(steer.content)
            events = _audit_events(tmp_path)
            notes = [event for event in events if event["kind"] == "parent_steering"]
            assert [note["data"]["seq"] for note in notes] == [1, 2]
            assert all(note["data"]["delivered"] for note in notes)
            assert events.index(notes[0]) > next(i for i, event in enumerate(events) if event["kind"] == "tool_result")
            assert "secret-token-123" not in str(notes)
        finally:
            release.set()
            await conversation.close()


@pytest.mark.asyncio
async def test_unread_steering_triggers_compaction_without_being_folded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A steer that alone puts the next request over-budget must survive the fold it triggers."""
    budget = 4_200
    config = delegating_config(child_tools=["report"])
    config.models["default"] = ModelConfig(provider="openai", id="child-model", context_window=budget)
    config.models["summary"] = ModelConfig(provider="openai", id="summary-model", context_window=16_000)
    config.defaults.compaction = CompactionConfig(model="summary", reserve_tokens=0)
    entered: asyncio.Queue[asyncio.Event] = asyncio.Queue()
    tool_result = "Raw report entry. " * 650
    older_steer = "Earlier parent criteria"
    unread_steer = ("Use the alternative procedure. " * 115).strip()

    async def hold() -> None:
        release = asyncio.Event()
        entered.put_nowait(release)
        await release.wait()

    async def write_report(_toolkit: object) -> str:
        """Return the intermediate report."""
        await hold()
        return tool_result

    conversation = _Conversation(tmp_path, monkeypatch, config=config)
    summary = summary_model(formatted_summary("Intermediate report summary"))
    report_call = tool_call("write_report", "report")
    with registered_report_tool() as reports:
        monkeypatch.setattr(reports, "write_report", write_report)
        await conversation.open([Await(hold), *answer("Draft")], calls(report_call), answer("Revised"))
        install_model_providers(monkeypatch, {"summary": summary})
        try:
            job_id, subagent_id = await _start(conversation)
            for update in (older_steer, unread_steer):
                release = await asyncio.wait_for(entered.get(), JOB_TEST_TIMEOUT)
                try:
                    assert json.loads(await _steer(conversation, subagent_id, update))["status"] == "queued"
                finally:
                    release.set()
            await wait_for_status(conversation.runtime, job_id, "completed")
        finally:
            await conversation.close()

    model = _child_model(conversation)
    _, saw_older, compacted = model.requests
    with_tool = (
        *saw_older.messages,
        Message(role="assistant", tool_calls=[report_call]),
        Message(role="tool", content=tool_result, tool_name="write_report", tool_call_id="report"),
    )
    unread = compacted.messages[-1]
    assert (
        model.request_tokens(replace(saw_older, messages=with_tool))
        <= budget
        < model.request_tokens(
            replace(saw_older, messages=(*with_tool, unread)),
        )
    )
    assert (unread.role, unread.content) == ("user", f"[PARENT STEERING UPDATE from leader]\n{unread_steer}")
    assert model.request_tokens(compacted) <= budget
    assert is_compaction_summary(compacted.messages[-2])
    assert [
        message for message in compacted.messages if message.role == "tool" or is_parent_steering_message(message)
    ] == [unread]
    (summary_request,) = summary.requests
    transcript = "\n".join(message.get_content_string() for message in summary_request.messages)
    assert older_steer in transcript
    assert "Raw report entry." in transcript
    assert "Use the alternative procedure." not in transcript


@pytest.mark.asyncio
@pytest.mark.parametrize("timing", ["streaming", "finishing", "cap", "hook"])
async def test_steer_at_text_exit(  # noqa: C901, PLR0915 - exercise four distinct steering boundaries
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timing: str,
) -> None:
    """Accepting a note and closing a text-only turn cannot both win; a request cap still stops the run."""
    entered: asyncio.Queue[asyncio.Event] = asyncio.Queue()

    async def hold() -> None:
        resume = asyncio.Event()
        entered.put_nowait(resume)
        await resume.wait()

    config = delegating_config()
    config.agents["code"].max_tool_calls_per_turn = 1  # Three model requests, including two extra steps.
    conversation = _Conversation(tmp_path, monkeypatch, config=config)
    text = answer("Draft")
    if timing == "hook":
        await conversation.open(text, answer("Revised"))

        @hook("turn:after_answer", agents=["code"])
        async def stop(ctx: AfterAnswerContext) -> None:
            if ctx.answer == "Draft":
                await hold()
            ctx.stop()

        publish_hook_plugin(config, conversation.paths, "stop", [stop])
    elif timing == "finishing":
        observe = observe_child_event

        async def observe_terminal(event: RunEvent) -> None:
            if isinstance(event, RunFinished):
                await hold()  # Loop ended, but the session and job still say running.
            await observe(event)

        monkeypatch.setattr(ai, "observe_child_event", observe_terminal)
        await conversation.open(text)
    else:
        held_turn = [text[0], Await(hold), *text[1:]]
        turns = (
            [calls(tool_call("unavailable_tool", str(i))) for i in range(2)] + [held_turn]
            if timing == "cap"
            else [held_turn, answer("Revised")]
        )
        await conversation.open(*turns)
    try:
        job_id, subagent_id = await _start(conversation)
        resume = await asyncio.wait_for(entered.get(), JOB_TEST_TIMEOUT)
        try:
            receipt = await _steer(conversation, subagent_id, "Feedback")
            if timing == "finishing":
                assert "no longer running (status: finishing)" in receipt
                assert "continue_subagent" in receipt
            else:
                assert json.loads(receipt)["seq"] == 1
        finally:
            resume.set()
        await wait_for_status(conversation.runtime, job_id, "completed")
        requests = _child_model(conversation).requests
        assert len(requests) == {"streaming": 2, "finishing": 1, "cap": 3, "hook": 2}[timing]
        if timing in {"streaming", "hook"}:
            first, second = requests[:2]
            assert second.messages[: len(first.messages)] == first.messages
            assert second.messages[-2].content == "Draft"
            assert str(second.messages[-1].content).endswith("Feedback")
        notes = [event["data"] for event in _audit_events(tmp_path) if event["kind"] == "parent_steering"]
        assert [note["delivered"] for note in notes] == {
            "streaming": [True],
            "hook": [True],
            "finishing": [],
            "cap": [False],
        }[timing]
        if timing == "cap":
            assert notes[-1]["message"] == "Feedback"
            job = await conversation.job(job_id)
            payload = await read_result_payload(conversation.runtime, job)
            assert isinstance(payload.value, str)
            assert json.loads(payload.value)["runtime"]["undelivered_steers"] == 1
        assert "status: completed" in await _steer(conversation, subagent_id, "Try later")
    finally:
        await conversation.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["approved", "denied"])
async def test_steer_waits_for_child_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decision: str) -> None:
    """The active mailbox survives approval and appends to the resumed request after the tool result."""
    conversation = _Conversation(tmp_path, monkeypatch)
    with registered_report_tool():
        await conversation.open(calls(tool_call("write_report", "gated")), answer("Resumed"))
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), conversation.runtime.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        try:
            job_id, subagent_id = await _start(conversation)
            await asyncio.wait_for(cards.posted.wait(), JOB_TEST_TIMEOUT)
            receipt = json.loads(await _steer(conversation, subagent_id, "Explain the decision"))
            assert receipt["child_status"] == "awaiting_approval"
            assert "resumes after approval" in receipt["note"]
            assert len(_child_model(conversation).requests) == 1
            cards.decision.set_result(BackgroundApprovalDecision(decision, "Human decision"))
            await wait_for_status(conversation.runtime, job_id, "completed")
            result, steer = _child_model(conversation).requests[-1].messages[-2:]
            assert (result.role, result.tool_call_id) == ("tool", "gated")
            assert is_parent_steering_message(steer)
            assert str(steer.content).endswith("Explain the decision")
        finally:
            if not cards.decision.done():
                cards.decision.cancel()
            await conversation.close()


@pytest.mark.asyncio
async def test_steer_reports_a_jobs_human_decision_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A human decision outside the child's model approval loop still appears in the steering receipt."""
    started, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        started.set()
        await release.wait()

    conversation = _Conversation(tmp_path, monkeypatch, config=delegating_config())
    await conversation.open([Await(hold), *answer("Draft")], answer("Steered"))
    try:
        job_id, subagent_id = await _start(conversation)
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        async with conversation.runtime.human_decision_wait(job_id, kind="desktop"):
            receipt = json.loads(await _steer(conversation, subagent_id, "Wait for the decision"))
            assert receipt["child_status"] == "awaiting_approval"
            assert "resumes after approval" in receipt["note"]
        receipt = json.loads(await _steer(conversation, subagent_id, "Decision received"))
        assert receipt["child_status"] == "running"
        release.set()
        await wait_for_status(conversation.runtime, job_id, "completed")
    finally:
        release.set()
        await conversation.close()


@pytest.mark.asyncio
async def test_steering_scope_live_grant_and_native_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the same caller in the same conversation can steer, and only while delegation remains authorized."""
    release = asyncio.Event()
    config = delegating_config()
    conversation = _Conversation(tmp_path, monkeypatch, config=config)
    started = asyncio.Event()

    async def hold() -> None:
        started.set()
        await release.wait()

    await conversation.open([Await(hold), *answer("Done")])
    try:
        job_id, subagent_id = await _start(conversation)
        context = turn_tool_context(config, conversation.paths, _IDENTITY)
        toolkit = DelegateTools("leader", conversation.paths, config, tmp_path, _IDENTITY, calls_as_jobs=True)
        function = next(f for f in adapt_toolkit(toolkit, key="delegate").functions if f.name == "steer_subagent")
        job_tool = JobTool(function=function, toolkit=toolkit, authority={})
        assert wait_mode(job_tool, depth=0, context=context) == "native"
        assert set(function.parameters["properties"]) == {"subagent_id", "message"}
        for depth, owner, jobs in [
            (1, _IDENTITY, False),
            (0, replace(_IDENTITY, channel="headless"), True),
            (0, _IDENTITY, False),
        ]:
            unavailable = DelegateTools(
                "leader",
                conversation.paths,
                config,
                tmp_path,
                owner,
                depth,
                calls_as_jobs=jobs,
            )
            assert "steer_subagent" not in unavailable.functions

        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        workflow_id, direct_id, missing_id = (digit * 32 for digit in "0123".replace(subagent_id[0], "")[:3])
        spliced = subagent_id[:12] + workflow_id[12:]
        hint = f'Subagent ID is not available in this conversation. Did you mean "{subagent_id}"?'
        for other in (
            replace(context, target=replace(context.target, resolved_thread_id="$other", session_id="other")),
            replace(context, requester_id="@other:example.org"),
            replace(context, agent_name="code", transport_agent_name="leader"),
            replace(context, transport_agent_name="team"),
        ):
            with tool_runtime_context(other):
                assert await toolkit.steer_subagent(subagent_id, "Probe") == STEERING_UNAVAILABLE
                assert await toolkit.steer_subagent(spliced, "Probe") == STEERING_UNAVAILABLE
        workflow = replace(
            delegation_child(await conversation.job(job_id)),
            subagent_id=workflow_id,
            workflow_run_id="wf",
        )
        direct = replace(workflow, subagent_id=direct_id, workflow_run_id=None)
        for retained in (workflow, direct):
            await reserve_subagent_turn(retained, owner=context.execution_identity, runtime_paths=conversation.paths)
        with tool_runtime_context(context):
            assert await toolkit.steer_subagent(spliced, "Probe") == hint
            assert await toolkit.steer_subagent(subagent_id + "0", "Probe") == hint
            refusal = await toolkit.steer_subagent(direct.subagent_id, "Probe")
            assert "running without an active steering channel" in refusal
            assert "continue_subagent" not in refusal
            assert await toolkit.steer_subagent(workflow.subagent_id, "Probe") == STEERING_UNAVAILABLE
            assert await toolkit.steer_subagent(workflow_id[:12] + subagent_id[12:], "Probe") == STEERING_UNAVAILABLE
            assert await toolkit.steer_subagent(missing_id, "Probe") == STEERING_UNAVAILABLE
        revoked = config.model_copy(deep=True)
        revoked.agents["leader"].delegate_to = []
        with tool_runtime_context(replace(context, config_provider=lambda: revoked)):
            assert "no longer an allowed target" in await toolkit.steer_subagent(subagent_id, "Probe")
        release.set()
        await wait_for_status(conversation.runtime, job_id, "completed")
        with tool_runtime_context(context):
            assert await toolkit.steer_subagent(spliced, "Probe") == hint
    finally:
        release.set()
        await conversation.close()


@pytest.mark.asyncio
async def test_steering_rechecks_the_running_self_copy_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Steering checks the child's saved model, not the parent's model or its new self-copy default."""
    config = delegating_config()
    config.models["fast"] = ModelConfig(provider="openai", id="fast")
    leader = config.agents["leader"]
    leader.delegate_to = ["leader"]
    leader.default_subagent_model, leader.allowed_subagent_models = "fast", ["fast"]
    started, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        started.set()
        await release.wait()

    conversation = _Conversation(tmp_path, monkeypatch, config=config)
    await conversation.open([Await(hold), *answer("Draft")], answer("Done"))
    install_model_providers(monkeypatch, {"fast": _child_model(conversation)})
    try:
        job_id, subagent_id = await _start(conversation, "leader")
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        assert json.loads(await _steer(conversation, subagent_id, "Add a summary"))["status"] == "queued"
        live = config.model_copy(deep=True)
        live.agents["leader"].default_subagent_model = None
        live.agents["leader"].allowed_subagent_models = ["default"]
        context = replace(turn_tool_context(config, conversation.paths, _IDENTITY), config_provider=lambda: live)
        toolkit = DelegateTools("leader", conversation.paths, config, tmp_path, _IDENTITY, calls_as_jobs=True)
        with tool_runtime_context(context):
            assert await toolkit.steer_subagent(subagent_id, "Another note") == (
                "Cannot delegate: model is not allowed. Allowed models: default."
            )
        release.set()
        await wait_for_status(conversation.runtime, job_id, "completed")
    finally:
        release.set()
        await conversation.close()


@pytest.mark.asyncio
async def test_steering_bounds_and_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate before enqueue, bound both queue and turn, and never attribute steering to the requester."""
    config = delegating_config()
    conversation = _Conversation(tmp_path, monkeypatch, config=config)
    await conversation.open()
    try:
        context = turn_tool_context(config, conversation.paths, _IDENTITY)
        toolkit = DelegateTools("leader", conversation.paths, config, tmp_path, _IDENTITY, calls_as_jobs=True)
        subagent_id = uuid4().hex
        with (
            tool_runtime_context(context),
            steering_channel(
                storage_root=conversation.paths.storage_root,
                subagent_id=subagent_id,
                job_id=subagent_id,
                child_agent_name="code",
                caller_agent_name="leader",
                owner=context.execution_identity,
                caller_depth=0,
                storage_bindings={},
                title="Report",
                peers=lambda _prefix: (),
            ) as channel,
        ):
            assert "must not be empty" in await toolkit.steer_subagent(subagent_id, "  ")
            assert "exceeds 4000 characters" in await toolkit.steer_subagent(subagent_id, "x" * 4001)
            for batch in range(4):
                for seq in range(batch * 5 + 1, batch * 5 + 6):
                    assert json.loads(await toolkit.steer_subagent(subagent_id, "Send summary"))["seq"] == seq
                assert "5 pending steering messages" in await toolkit.steer_subagent(subagent_id, "Overflow")
                assert [note.seq for note in channel.drain()] == list(range(batch * 5 + 1, batch * 5 + 6))
            assert "limit of 20" in await toolkit.steer_subagent(subagent_id, "Overflow")
    finally:
        await conversation.close()
    steer = Message(role="user", content="Send summary", meta=MessageMeta(parent_steering=True))
    prompt = Message(role="user", content="Original task")
    assert is_parent_steering_message(Message.from_dict(steer.to_dict()))
    assert _current_prompt([steer, prompt], None) is prompt
    assert not _is_turn_input(steer)
    run = RunRecord(run_id="child", session_id="session", status=RunStatus.completed, messages=[prompt, steer])
    assert [(u.kind, u.unredacted) for u in utterances(run)] == [("said", "Original task")]
    assert [(u.kind, u.unredacted) for u in utterances(run, agent_work=True)][-1] == ("runtime", "Send summary")
