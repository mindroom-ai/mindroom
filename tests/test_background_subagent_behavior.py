"""What a requester and the leader's model see of a subagent that runs as a background job.

A leader reply delegates to ``code`` with background tool jobs on, and each test reads only what reaches a person or a
model: the call's answer, the job a handle or listing names, its approval cards, and how it ends.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import nio
import pytest
from structlog.testing import capture_logs

from mindroom import ai
from mindroom.agent_loop import run as agent_loop_run
from mindroom.approval import manager as approval_manager
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.matrix import MatrixSyncConfig
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.custom_tools import delegate as delegate_tools
from mindroom.custom_tools.triggers import _require_script_check_authoring
from mindroom.delegation import execution as delegation_execution
from mindroom.delegation import lifecycle as delegation_lifecycle
from mindroom.delegation import recovery as delegation_recovery
from mindroom.delegation.activity import ActivityFeed
from mindroom.delegation.background import delegation_child
from mindroom.delegation.continuation import checkpoint_tool_trace
from mindroom.delegation.hooks import after_delegation as hooks_after_delegation
from mindroom.delegation.hooks import before_delegation as hooks_before_delegation
from mindroom.delegation.lifecycle import reserve_child_turn
from mindroom.delegation.recovery import read_child_run
from mindroom.delegation.sessions import SUBAGENT_BUSY, SubagentSessionError
from mindroom.delegation.state import RESTART_INTERRUPTION_REASON, TERMINAL_CHILD_STATUSES, child_execution_identity
from mindroom.delegation.storage import open_child_storage
from mindroom.delegation.targets import lookup_follow_up_target
from mindroom.event_journal.approval_calls import BackgroundApprovalDecision, CallKey, tool_job_run_id
from mindroom.event_journal.approval_cards import ApprovalDecisionMetadata
from mindroom.event_journal.replies import ReplyStopped
from mindroom.history.interrupted_replay import stopped_attempt_account
from mindroom.history.run_checkpoint import INTERRUPTED_CALL_RESULT
from mindroom.hooks.context import HookBindings
from mindroom.hooks.decorators import hook
from mindroom.live_frames.subagents import _run_meta
from mindroom.llm.events import RunFinished
from mindroom.llm.messages import is_parent_steering_message
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.orchestration import tool_job_runtime as tool_job_coordinator
from mindroom.prompts import BACKGROUND_JOBS_CONTINUED_NOTICE, SUBAGENT_RESTART_CONTINUATION_PROMPT
from mindroom.providers.identity import model_identity
from mindroom.reactive_triggers.store import ReactiveTriggerStoreError
from mindroom.response_sources import ResponseSources
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.session_storage import store as conversation_store
from mindroom.tool_jobs.client_cancel import cancel_stopped_reply_jobs, conversation_jobs
from mindroom.tool_jobs.control import current_job_id
from mindroom.tool_jobs.conversation import current_source_turn
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.instances import pin_background_tool_jobs
from mindroom.tool_jobs.notices import JobNotices, job_notice_context, turn_start_job_context_messages
from mindroom.tool_jobs.publication import _jobs_state_content
from mindroom.tool_jobs.runtime import _REPLY_STOPPED_REASON, describe_job, register_background_runtime
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import POLICY_CONFIRMATION_APPROVAL_TYPE
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.access_schema_support import with_responder_access
from tests.delegation_helpers import (
    ScriptedAgents,
    _delegate_runtime_context,
    _runtime_paths,
    registered_report_tool,
    subagent_id_from_result,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.reply_span_helpers import reply_span, seed_finished_reply
from tests.scripted_agent_helpers import PROBE_TOOL, registered_probe_tools
from tests.support.approvals import FakeApprovalTransport, approval_manager_for_test
from tests.support.plugins import publish_hook_plugin
from tests.tool_job_helpers import (
    DELEGATING_REQUESTER,
    JOB_BOT_PRINCIPAL,
    JOB_TEST_TIMEOUT,
    DelegatingLeader,
    JobApprovalCards,
    answer_of,
    continue_stopped_jobs,
    delegating_config,
    intercept_job_saves,
    lookup,
    saved_job_card_decision,
    saved_jobs,
    settle_stopped_subagent,
    stopped_job_coordinator,
    tool_job_runtime,
    wait_for_status,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping
    from pathlib import Path

    from mindroom.approval.tool_approval import BackgroundScriptToolOrigin
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.hooks import _DelegationHookState
    from mindroom.delegation.state import DelegationChild
    from mindroom.delegation.targets import _FollowUpLookup
    from mindroom.hooks.context import AfterAnswerContext
    from mindroom.llm.events import RunEvent
    from mindroom.reply_scope import SpanHandle
    from mindroom.tool_jobs.runtime import BackgroundJob, JobGrant
    from tests.tool_job_helpers import ProcessRuntime

_IDENTITY = ToolExecutionIdentity("matrix", "leader", DELEGATING_REQUESTER, "!room:example.org", None, None, "parent")


def _config() -> Config:
    """The leader delegates to ``code``, whose ``write_report`` asks for approval, with background tool jobs on."""
    return delegating_config(
        child_tools=["report"],
        rules=[ApprovalRuleConfig(match="write_report", action="require_approval")],
    )


@dataclass
class _Conversation:
    """One requester's conversation with the leader, over one process's job runtime."""

    tmp_path: Path
    monkeypatch: pytest.MonkeyPatch
    config: Config = field(default_factory=_config)
    allowed: bool = True
    grant: Callable[[BackgroundJob], JobGrant] | None = None
    crashed: list[ProcessRuntime] = field(default_factory=list)
    runtime: ProcessRuntime = field(init=False)
    paths: RuntimePaths = field(init=False)
    agents: ScriptedAgents = field(init=False)
    turns: int = 0

    async def open(self, *code_turns: list) -> None:
        self.paths = _runtime_paths(self.tmp_path)
        pin_background_tool_jobs(self.config, self.paths)
        await self._start_runtime()
        self.agents = ScriptedAgents({"code": ScriptedModel(list(code_turns))})
        self.agents.install(self.monkeypatch)

    async def _start_runtime(self) -> None:
        self.runtime = await tool_job_runtime(
            self.tmp_path,
            grant=self.grant or (lambda _job: "allowed" if self.allowed else "denied"),
            cancel=settle_stopped_subagent(self.config, self.paths),
            continues=tool_job_coordinator._is_subagent_job,
            source_turn=current_source_turn,
            reply_stopped=self._reply_stopped,
        )
        register_background_runtime(self.paths, self.runtime)

    async def _reply_stopped(self, job: BackgroundJob) -> bool:
        """Read a job's reply as the coordinator's runtime does when it recovers."""
        return await stopped_job_coordinator(self.runtime, self.config, self.paths, None)._reply_stopped(job)

    async def restart(self, *, crash: bool = False, continue_jobs: bool = True) -> None:
        """Stop this process, in order or by a crash that runs none of its code, and recover in the next one.

        A crashed process's work stays where it stopped until ``close``; the next process takes its jobs over, and its
        worker's first pass continues or settles the subagent jobs the restart stopped, unless deferred by the test.
        """
        if crash:
            self.crashed.append(self.runtime)
        else:
            await self.runtime.shutdown()
        await self._start_runtime()
        await self.runtime.recover()
        if continue_jobs:
            await self.continue_stopped()

    async def continue_stopped(self) -> None:
        """Run the worker's pass over the subagent jobs a restart stopped, in the conversation its bot rebuilds."""
        context = _delegate_runtime_context(self.config, self.paths, execution_identity=_IDENTITY)
        await continue_stopped_jobs(self.runtime, self.config, self.paths, context)

    async def kill(self, *, settle: bool) -> None:
        """End this process's tasks without an orderly shutdown, then recover and continue in the next one.

        With ``settle``, the tasks unwind as an event-loop teardown lets them, which settles each running child; without,
        the process dies before any of that code runs, and each child's turn stays as its last save left it.
        """
        tasks = [entry.task for entry in self.runtime._entries.values() if entry.task is not None]
        with self.monkeypatch.context() as patch:
            if not settle:
                patch.setattr(delegation_execution, "interrupt_stopped_child", _leave_child)
                patch.setattr(agent_loop_run, "_store_interrupted", _leave_run)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        await self.runtime.close_journal()
        await self._start_runtime()
        await self.runtime.recover()
        await self.continue_stopped()

    async def close(self) -> None:
        """Stop the current process and end the work any crashed one left behind."""
        await self.runtime.shutdown()
        for crashed in self.crashed:
            tasks = [entry.task for entry in crashed._entries.values() if entry.task is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await crashed.close_journal()

    async def reply(
        self,
        *steps: list,
        owner: ToolExecutionIdentity = _IDENTITY,
        **source_turn: str | int | None,
    ) -> RunRecord:
        """Run one leader reply whose model takes ``steps``; its subagents run as the leader's real children."""
        self.turns += 1
        context = _delegate_runtime_context(self.config, self.paths, execution_identity=owner)
        context = replace(
            context,
            hooks=HookBindings(registry=context.plugins.hooks),
            membership_turn_id=f"$turn{self.turns}",
            **source_turn,
        )
        leader = DelegatingLeader(self.config, self.paths, owner, self.agents)
        with tool_runtime_context(context):
            return await asyncio.wait_for(
                leader.reply(*steps, run_id=f"reply{self.turns}"),
                JOB_TEST_TIMEOUT,
            )

    async def job(self, job_id: str) -> BackgroundJob:
        return await lookup(self.runtime, job_id, owner=_IDENTITY, depth=0)


@dataclass
class _Reply:
    """A real reply of the leader's bot, in which the conversation's replies ran, and its Stop."""

    conversation: _Conversation
    span: SpanHandle
    stops: int = 0

    async def stop(self, *, applied: bool = True) -> None:
        """Record a Stop of the reply in its journal; without ``applied``, the process dies before the Stop's effects."""
        self.stops += 1
        principal = self.conversation.runtime.journal.principal(JOB_BOT_PRINCIPAL)
        stopped = await principal.replies.stop(self.span.reply_id, receipt_order=self.stops, now_ns=time.time_ns())
        assert stopped is not None
        assert ReplyStopped(self.span.reply_id) in stopped.post_commit
        if applied:
            await cancel_stopped_reply_jobs(self.conversation.paths, self.span.reply_id)


@asynccontextmanager
async def _replying(conversation: _Conversation, *, regenerates: str | None = None) -> AsyncIterator[_Reply]:
    """Run the block's leader replies in a real reply of its bot, so the jobs they start name it.

    With ``regenerates``, the reply is the finished one shown as that event, which an edit regenerates in place.
    """
    principal = conversation.runtime.journal.principal(JOB_BOT_PRINCIPAL)
    async with reply_span(
        principal,
        source_event_id="$source",
        room_id="!room:example.org",
        placeholder_event_id=None if regenerates else "$reply",
        regenerated_event_id=regenerates,
    ) as span:
        yield _Reply(conversation, span)


async def _leave_child(_child: object, **_kwargs: object) -> None:
    """Stand in for the settlement a process that dies never runs."""


async def _leave_run(*_args: object, **_kwargs: object) -> None:
    """Stand in for the terminal store a process that dies never runs: the run's row stays as its last save."""


def _held_child() -> tuple[asyncio.Event, list]:
    """Return a child turn that starts and then never finishes, with the event its start sets."""
    started = asyncio.Event()

    async def hold() -> None:
        started.set()
        await asyncio.Event().wait()

    return started, [Await(hold), *answer("Never")]


def _delegate(call_id: str, **budget: float) -> list:
    return calls(tool_call("run_subagent", call_id, task="Report", agent_name="code", **budget))


@pytest.mark.asyncio
async def test_a_released_wait_answers_with_a_handle_that_names_the_subagent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The handle names the child agent and its reusable subagent ID; a later wait reads the child's answer."""
    release = asyncio.Event()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open([Await(release.wait), *answer("Exact child result")])
    try:
        record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
        assert record.status is RunStatus.completed
        handle = json.loads(str(answer_of(record, "first").content))
        assert set(handle) == {"job_id", "subagent_id", "status", "tool", "summary", "summary_truncated", "note"}
        assert f'job(action="wait", job_id="{handle["job_id"]}")' in handle["note"]
        assert (handle["tool"], handle["status"]) == ("code", "running")
        job = await conversation.job(handle["job_id"])
        assert job.kind == "delegation"
        assert describe_job(job, short=True) == f"`{handle['job_id'][:8]}` (code subagent)"
        release.set()
        await wait_for_status(conversation.runtime, handle["job_id"], "completed")
        read = await conversation.reply(
            calls(tool_call("job", "wait", action="wait", job_id=handle["job_id"])),
            answer("Read"),
        )
        delivery = json.loads(str(answer_of(read, "wait").content))
        assert delivery["result"] == "Exact child result"
        assert f"Subagent ID: {handle['subagent_id']}" in delivery["receipt"]
    finally:
        release.set()
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_a_waiting_parent_reads_the_childs_answer_and_a_follow_up_continues_the_same_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parent that waits gets the answer as its call's result; ``continue_subagent`` reuses the child's session."""
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(answer("First answer"), answer("Second answer"))
    try:
        reply = await conversation.reply(_delegate("first"), answer("Done"))
        first = answer_of(reply, "first").content
        assert json.loads(str(first))["result"] == "First answer"
        subagent_id = subagent_id_from_result(first)
        follow_up = calls(tool_call("continue_subagent", "again", subagent_id=subagent_id, message="And now?"))
        second = json.loads(str(answer_of(await conversation.reply(follow_up, answer("Done")), "again").content))
        assert second["result"] == "Second answer"
        assert second["receipt"].endswith(f"Subagent ID: {subagent_id}")
        (_, resumed) = conversation.agents.models["code"].requests
        assert [message.content for message in resumed.messages if message.role == "assistant"][-1] == "First answer"
        jobs = conversation.runtime.retained_jobs()
        assert [(job.kind, job.tool_name, job.status) for job in jobs] == [("delegation", "code", "completed")] * 2
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["approved", "denied", "cancelled"])
async def test_a_childs_gated_call_asks_as_a_phase_of_its_subagents_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decision: str,
) -> None:
    """The job posts the card and waits for it; the parent's reply is never paused by the child's approval."""
    conversation = _Conversation(tmp_path, monkeypatch)
    with registered_report_tool() as reports:
        await conversation.open(calls(tool_call("write_report", "write-once")), answer("Child done"))
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), conversation.runtime.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        try:
            record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            assert record.status is RunStatus.completed
            job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
            await asyncio.wait_for(cards.posted.wait(), JOB_TEST_TIMEOUT)
            assert (await conversation.job(job_id)).status == "awaiting_approval"
            assert [run_id for run_id, _call_id, _tool in cards.requested] == [tool_job_run_id(job_id)]
            assert reports.written == []
            if decision == "cancelled":
                await conversation.runtime.request_cancel(job_id)
            else:
                cards.decision.set_result(BackgroundApprovalDecision(decision, "Not now"))
            status = {"approved": "completed", "denied": "completed", "cancelled": "cancelled"}[decision]
            await wait_for_status(conversation.runtime, job_id, status)
            assert reports.written == (["written"] if decision == "approved" else [])
            child_run = await read_child_run(
                delegation_child(await conversation.job(job_id)),
                conversation.config,
                conversation.paths,
            )
            assert child_run is not None
            assert child_run.status is (RunStatus.cancelled if decision == "cancelled" else RunStatus.completed)
        finally:
            if not cards.decision.done():
                cards.decision.cancel()
            await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_approving_a_background_child_cannot_resume_a_revoked_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hot reload can revoke the child's model while the operator is deciding on its tool call."""
    config = _config()
    config.models["saved"] = ModelConfig(provider="openai", id="scripted-saved")
    config.models["replacement"] = ModelConfig(provider="openai", id="scripted-replacement")
    config.agents["leader"].allowed_subagent_models = ["saved"]
    config.agents["code"].model = "saved"
    live = config
    conversation = _Conversation(tmp_path, monkeypatch, config=config)
    with registered_report_tool() as reports:
        await conversation.open(calls(tool_call("write_report", "write-once")), answer("Child done"))
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), conversation.runtime.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        context = replace(
            _delegate_runtime_context(config, conversation.paths, execution_identity=_IDENTITY),
            config_provider=lambda: live,
        )
        leader = DelegatingLeader(config, conversation.paths, _IDENTITY, conversation.agents)
        try:
            with tool_runtime_context(context):
                parent = await leader.reply(_delegate("first", background_after=0), answer("Parent free"))
            job_id = json.loads(str(answer_of(parent, "first").content))["job_id"]
            await asyncio.wait_for(cards.posted.wait(), JOB_TEST_TIMEOUT)
            assert (await conversation.job(job_id)).status == "awaiting_approval"
            live = config.model_copy(deep=True)
            live.agents["leader"].allowed_subagent_models = ["replacement"]
            live.agents["code"].model = "replacement"
            cards.decision.set_result(BackgroundApprovalDecision("approved", None))
            await wait_for_status(conversation.runtime, job_id, "failed")
            job = await conversation.job(job_id)
            assert delegation_child(job).status == "failed"
            assert job.result is not None
            assert "Cannot delegate: model is not allowed. Allowed models: replacement." in job.result
            assert "saved" not in job.result
            assert reports.written == []
            assert len(conversation.agents.models["code"].requests) == 1
        finally:
            if not cards.decision.done():
                cards.decision.cancel()
            await conversation.close()


_KEY = ConversationKey("leader", "!room:example.org", None, DELEGATING_REQUESTER, silent=False)
# How a process stops: in order, by an event-loop teardown that unwinds its tasks, or dead before any cleanup runs.
_STOPS = pytest.mark.parametrize("stop", ["restart", "teardown", "crash"])


async def _stop(conversation: _Conversation, stop: str) -> None:
    if stop == "restart":
        await conversation.restart()
    else:
        await conversation.kill(settle=stop == "teardown")


def _hang(call_id: str) -> list:
    """A child turn whose shell call keeps running until its turn is stopped."""
    return calls(tool_call("run_shell_command", call_id, cmd="sleep 60"))


def _declined(logs: list) -> list[tuple[str, str]]:
    """Return the job and reason of each log line that says a stopped subagent job ends instead of continuing."""
    event = "Subagent job ends instead of continuing after a restart"
    return [(log["job_id"], log["reason"]) for log in logs if log["event"] == event]


def _sent(request: object) -> list[tuple[str, object, str | None]]:
    return [(m.role, m.content, m.tool_call_id) for m in request.messages if m.role != "system"]  # type: ignore[attr-defined]


@pytest.mark.asyncio
@_STOPS
async def test_a_subagent_a_restart_stopped_continues_from_its_own_calls_and_its_job_gives_its_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """A restart mid-call never ends the job: its child goes on after its own calls, and the job gives the answer."""
    with registered_probe_tools() as probe:
        conversation = _Conversation(tmp_path, monkeypatch, config=delegating_config(child_tools=[PROBE_TOOL]))
        await conversation.open(calls(tool_call("read_file", "read", path="a")), _hang("shell"), answer("Continued"))
        try:
            record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            handle = json.loads(str(answer_of(record, "first").content))
            await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
            await _stop(conversation, stop)
            await wait_for_status(conversation.runtime, handle["job_id"], "completed")
            job = await conversation.job(handle["job_id"])
            assert job.result is not None
            assert job.result.startswith("Continued")
            assert job.adapter["child"]["subagent_id"] == handle["subagent_id"]
            assert job.adapter["restart_continuations"] == 1
            _first, cut_short, continued = conversation.agents.models["code"].requests
            # The continuation's request extends the cut-short run's last request unchanged, so a prompt cache holds.
            sent, replayed = _sent(cut_short), _sent(continued)
            assert replayed[: len(sent)] == sent
            assert [(role, call_id) for role, _content, call_id in replayed[len(sent) :]] == [
                ("assistant", None),
                ("tool", "shell"),
                ("user", None),
            ]
            assert replayed[-2][1] == INTERRUPTED_CALL_RESULT
            assert SUBAGENT_RESTART_CONTINUATION_PROMPT in str(replayed[-1][1])
            read = await conversation.reply(
                calls(tool_call("job", "wait", action="wait", job_id=handle["job_id"])),
                answer("Read"),
            )
            delivery = json.loads(str(answer_of(read, "wait").content))
            assert delivery["result"] == "Continued"
            assert f"Subagent ID: {handle['subagent_id']}" in delivery["receipt"]
        finally:
            await conversation.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("origin", "correlation", "refusal"),
    [
        (None, "human:123", "direct agent turn"),
        ("job_follow_up", "human:123", "unattended automation"),
        (None, "workflow:abc", "background script or workflow"),
    ],
)
async def test_a_continued_child_keeps_the_turn_that_delegated_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    origin: str | None,
    correlation: str,
    refusal: str,
) -> None:
    """A restarted child keeps its parent's provenance, including the restrictions on script_check authoring."""
    started, held = _held_child()
    seen = []

    async def observe() -> None:
        context = get_tool_runtime_context()
        assert context is not None
        provenance = (
            context.automation_origin,
            context.hook_source,
            context.correlation_id,
            context.parent_turn_id,
            context.message_received_depth,
        )
        seen.append(provenance)
        with pytest.raises(ReactiveTriggerStoreError, match=refusal):
            _require_script_check_authoring(context)

    config = delegating_config(child_tools=["triggers", "script"])
    conversation = _Conversation(tmp_path, monkeypatch, config=config)
    await conversation.open(held, [Await(observe), *answer("Continued")])
    try:
        record = await conversation.reply(
            _delegate("first", background_after=0),
            answer("Parent free"),
            automation_origin=origin,
            hook_source="observer",
            correlation_id=correlation,
            turn_id="parent-turn",
            message_received_depth=2,
        )
        job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        await conversation.restart()
        waited = await conversation.runtime.wait(job_id, owner=_IDENTITY, depth=0, timeout=JOB_TEST_TIMEOUT)
        assert waited.job.status == "completed", waited.job.result
        assert seen == [(origin, "observer", correlation, "parent-turn", 2)]
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_the_frames_say_a_restart_cut_a_turn_short_and_not_that_its_continuation_was(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An orderly restart ends the cut-short turn's frames as interrupted by it, not cancelled; its continuation's not."""
    snapshots: list[Any] = []
    continued = asyncio.Event()

    def sink(snapshot: Any) -> None:  # noqa: ANN401
        snapshots.append(snapshot)
        if snapshot.status == "completed":
            continued.set()

    monkeypatch.setattr(delegation_lifecycle, "_subagent_sink", lambda *_: sink)
    with registered_probe_tools() as probe:
        conversation = _Conversation(tmp_path, monkeypatch, config=delegating_config(child_tools=[PROBE_TOOL]))
        await conversation.open(calls(tool_call("read_file", "read", path="a")), _hang("shell"), answer("Continued"))
        try:
            record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            handle = json.loads(str(answer_of(record, "first").content))
            await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
            await conversation.restart()
            await wait_for_status(conversation.runtime, handle["job_id"], "completed")
        finally:
            await conversation.close()

    def ends() -> list[tuple[str, object]]:
        frames = [_run_meta(snapshot, full=True) for snapshot in snapshots]
        return [(frame["status"], frame.get("interrupted_by_restart")) for frame in frames if "result" in frame]

    await asyncio.wait_for(continued.wait(), JOB_TEST_TIMEOUT)
    assert len({snapshot.delegation_id for snapshot in snapshots}) == 2
    assert ends() == [("failed", True), ("completed", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["settlement_raises", "teardown_without_settlement"])
async def test_a_shutdown_that_does_not_settle_the_turn_still_ends_its_frames_once_as_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """The cut-short turn's exit ends its feed itself, so no settlement that fails or never runs leaves it running."""
    snapshots: list[Any] = []
    ended = asyncio.Event()

    def sink(snapshot: Any) -> None:  # noqa: ANN401
        snapshots.append(snapshot)
        if snapshot.delegation_id == snapshots[0].delegation_id and snapshot.status in TERMINAL_CHILD_STATUSES:
            ended.set()

    async def unreadable(*_args: object) -> None:
        msg = "storage unavailable"
        raise OSError(msg)

    monkeypatch.setattr(delegation_lifecycle, "_subagent_sink", lambda *_: sink)
    with registered_probe_tools() as probe:
        conversation = _Conversation(tmp_path, monkeypatch, config=delegating_config(child_tools=[PROBE_TOOL]))
        await conversation.open(calls(tool_call("read_file", "read", path="a")), _hang("shell"), answer("Continued"))
        try:
            await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
            if stop == "settlement_raises":
                monkeypatch.setattr(delegation_recovery, "read_child_run", unreadable)
                await conversation.restart()
            else:
                # The loop's teardown cancels the job's task and no settlement runs, nor any later process's recovery.
                monkeypatch.setattr(delegation_execution, "interrupt_stopped_child", _leave_child)
                tasks = [entry.task for entry in conversation.runtime._entries.values() if entry.task is not None]
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.wait_for(ended.wait(), JOB_TEST_TIMEOUT)
        finally:
            monkeypatch.undo()
            await conversation.close()

    cut_short = snapshots[0].delegation_id
    ends = [s for s in snapshots if s.delegation_id == cut_short and s.status in TERMINAL_CHILD_STATUSES]
    assert [(s.status, s.result_preview, s.interrupted_by_restart) for s in ends] == [
        ("failed", RESTART_INTERRUPTION_REASON, True),
    ]
    assert ActivityFeed.find(cut_short) is None


@pytest.mark.asyncio
async def test_a_subagent_a_release_before_the_upgrade_stopped_still_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn settled with the reason earlier releases wrote on their way down still continues after the upgrade."""
    old_reason = "Subagent turn was interrupted by a restart. Send a follow-up to continue its history."
    monkeypatch.setattr(delegation_recovery, "RESTART_INTERRUPTION_REASON", old_reason)
    with registered_probe_tools() as probe:
        conversation = _Conversation(tmp_path, monkeypatch, config=delegating_config(child_tools=[PROBE_TOOL]))
        await conversation.open(calls(tool_call("read_file", "read", path="a")), _hang("shell"), answer("Continued"))
        try:
            record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            handle = json.loads(str(answer_of(record, "first").content))
            await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
            await conversation.restart()
            await wait_for_status(conversation.runtime, handle["job_id"], "completed")
            job = await conversation.job(handle["job_id"])
            assert (job.result or "").startswith("Continued")
            assert job.adapter["restart_continuations"] == 1
        finally:
            await conversation.close()


@pytest.mark.asyncio
@_STOPS
@pytest.mark.parametrize("gated", ["run_shell_command", "dangerous"])
async def test_a_subagent_stopped_after_an_approval_resumed_it_continues_from_its_own_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
    gated: str,
) -> None:
    """A child an approval resumed saves its run as a fresh one does, so a crash keeps its work.

    The crash lands in the shell call: the call the approval let run, or one the child made after its approved call.
    """
    rule = ApprovalRuleConfig(match=gated, action="require_approval")
    config = delegating_config(child_tools=[PROBE_TOOL], rules=[rule])
    before = (
        tool_call("dangerous", "danger", value=1) if gated == "dangerous" else tool_call("read_file", "read", path="a")
    )
    with registered_probe_tools() as probe:
        conversation = _Conversation(tmp_path, monkeypatch, config=config)
        await conversation.open(calls(before), _hang("shell"), answer("Continued"))
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), conversation.runtime.journal)
        cards.decision.set_result(BackgroundApprovalDecision("approved", None))
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        try:
            record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
            # The shell call runs after the approval: the job works again, and the pause stored its child's run last.
            await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
            assert [tool for _run_id, _call_id, tool in cards.requested] == [gated]
            assert (await conversation.job(job_id)).status == "running"
            await _stop(conversation, stop)
            await wait_for_status(conversation.runtime, job_id, "completed")
            job = await conversation.job(job_id)
            assert str(job.result).startswith("Continued")
            assert job.adapter["restart_continuations"] == 1
            _first, cut_short, continued = conversation.agents.models["code"].requests
            sent, replayed = _sent(cut_short), _sent(continued)
            assert replayed[: len(sent)] == sent
            assert [(role, call_id) for role, _content, call_id in replayed[len(sent) :]] == [
                ("assistant", None),
                ("tool", "shell"),
                ("user", None),
            ]
            assert replayed[-2][1] == INTERRUPTED_CALL_RESULT
            assert SUBAGENT_RESTART_CONTINUATION_PROMPT in str(replayed[-1][1])
        finally:
            await conversation.close()


@pytest.mark.asyncio
async def test_a_continued_subagent_is_told_its_calls_when_its_history_limits_leave_them_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """History limits apply to a recovered run as to any turn, so the prompt names the cut-short run's calls itself."""
    config = delegating_config(child_tools=[PROBE_TOOL])
    config.agents["code"].max_tool_calls_from_history = 0
    hooked: list[dict] = []
    before_delegation = hooks_before_delegation

    async def hook(**call: Any) -> object:  # noqa: ANN401
        hooked.append(call["arguments"])
        return await before_delegation(**call)

    monkeypatch.setattr(delegation_execution, "before_delegation", hook)
    with registered_probe_tools() as probe:
        conversation = _Conversation(tmp_path, monkeypatch, config=config)
        await conversation.open(calls(tool_call("read_file", "read", path="a")), _hang("shell"), answer("Continued"))
        try:
            record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
            await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
            await conversation.kill(settle=False)
            await wait_for_status(conversation.runtime, job_id, "completed")
            _first, _cut_short, continued = conversation.agents.models["code"].requests
            sent = _sent(continued)
            assert [call_id for role, _content, call_id in sent if role == "tool"] == []
            prompt = str(sent[-1][1])
            instruction = prompt.split("\n\n", 1)[0]
            assert f"{SUBAGENT_RESTART_CONTINUATION_PROMPT} The previous attempt made" in instruction
            assert "and do not report it as succeeded unless verified." in instruction
            assert "The `read_file` tool finished with input preview" in prompt
            assert "The `run_shell_command` tool was still running with input preview" in prompt
            assert "check before repeating it" in prompt
            # The account is the child's input only: the turn's label, which the room shows, stays its task, and the
            # job keeps the prompt in its adapter, which no room or model reads.
            assert "contents of a" in prompt
            job = await conversation.job(job_id)
            assert delegation_child(job).task == hooked[-1]["message"] == "Report"
            assert job.adapter["continuation_prompt"] in prompt
            assert "contents of a" not in json.dumps(asdict(replace(job, adapter={"child": job.adapter["child"]})))
        finally:
            await conversation.close()


@pytest.mark.parametrize("target", ["sharing_write", " sharing.sharing_write "])
def test_subagent_continuation_recovers_bounded_previews_for_retired_calls(target: str) -> None:
    """The child account keeps outcomes even when full tool history is disabled."""
    config = delegating_config()
    config.agents["code"].max_tool_calls_from_history = 0
    config.defaults.tool_trace_preview.max_result_chars = 64
    run = RunRecord(
        run_id="child",
        tools=[
            ToolExecution(
                tool_call_id="read",
                tool_name="sharing_read",
                tool_args={"action": "get_item", "item_id": "fixture-input"},
                result="x" * 100,
            ),
            ToolExecution(
                tool_call_id="write",
                tool_name="call_tool",
                tool_args={"name": target, "arguments": {"action": "stage_item", "title": "fixture-input"}},
                result="fixture-validation-error",
                is_error=True,
            ),
        ],
    )

    instruction, account = stopped_attempt_account(checkpoint_tool_trace(run, config), partial_text="")
    assert "Failed calls did not complete successfully and may have had partial side effects" in instruction
    assert "a read-only call whose shortened result is not enough may run again" in instruction
    assert f'finished with input preview "action=get_item" and output preview "{"x" * 63}…"' in account
    assert "failed with input preview" in account
    assert "stage_item" in account
    assert 'error preview "Private sharing call failed; details are hidden."' in account
    assert "fixture-" not in account


@pytest.mark.asyncio
async def test_a_continued_subagent_is_told_its_task_when_its_history_keeps_one_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A history limit can leave the cut-short turn's task out, so each continuation's prompt states that task."""
    config = delegating_config(child_tools=[PROBE_TOOL])
    config.agents["code"].num_history_messages = 1
    with registered_probe_tools() as probe:
        conversation = _Conversation(tmp_path, monkeypatch, config=config)
        await conversation.open(
            calls(tool_call("read_file", "read", path="a")),
            _hang("one"),
            _hang("two"),
            answer("Continued"),
        )
        try:
            record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
            for _restart in range(2):
                await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
                probe.running.clear()
                await conversation.kill(settle=False)
            await wait_for_status(conversation.runtime, job_id, "completed")
            requests = conversation.agents.models["code"].requests
            for continued in (requests[2], requests[3]):
                prompt = str(_sent(continued)[-1][1])
                assert SUBAGENT_RESTART_CONTINUATION_PROMPT in prompt
                assert "<interrupted_task>\nReport\n</interrupted_task>" in prompt
            assert delegation_child(await conversation.job(job_id)).task == "Report"
        finally:
            await conversation.close()


@pytest.mark.asyncio
async def test_a_continuation_stopped_before_its_first_call_is_sent_the_same_prompt_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A continuation that called no tool left nothing in history, so the next one is sent what it was sent.

    The prompt was built once, from the run the first restart cut short, and saved with the job: the account of that
    run's calls is still in it, which a history limit may leave out of the child's history.
    """
    config = delegating_config(child_tools=[PROBE_TOOL])
    config.agents["code"].num_history_messages = 1
    started, held = _held_child()
    with registered_probe_tools() as probe:
        conversation = _Conversation(tmp_path, monkeypatch, config=config)
        await conversation.open(
            calls(tool_call("read_file", "read", path="a")),
            _hang("one"),
            held,
            answer("Continued"),
        )
        try:
            record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
            await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
            await conversation.kill(settle=False)
            await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
            await conversation.kill(settle=False)
            await wait_for_status(conversation.runtime, job_id, "completed")
            *_cut_short, first, second = conversation.agents.models["code"].requests
            prompt = str(_sent(second)[-1][1])
            assert prompt == str(_sent(first)[-1][1])
            assert prompt.split("\n\n", 2)[1] == "<interrupted_task>\nReport\n</interrupted_task>"
            assert "The `read_file` tool finished with input preview" in prompt
            assert "The `run_shell_command` tool was still running with input preview" in prompt
            job = await conversation.job(job_id)
            assert delegation_child(job).task == "Report"
            assert job.adapter["restart_continuations"] == 2
        finally:
            await conversation.close()


@pytest.mark.asyncio
async def test_a_continued_subagents_own_subagent_is_sent_its_own_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The continuation prompt starts only the continued turn: a subagent that turn starts later is sent its task."""
    rule = ApprovalRuleConfig(match="dangerous", action="require_approval")
    config = delegating_config(child_tools=[PROBE_TOOL], rules=[rule])
    config.agents["code"].delegate_to = ["helper"]
    config.agents["helper"] = AgentConfig(display_name="Helper")
    with_responder_access(config, "helper", users=[DELEGATING_REQUESTER])
    with registered_probe_tools() as probe:
        conversation = _Conversation(tmp_path, monkeypatch, config=config)
        await conversation.open(
            calls(tool_call("read_file", "read", path="a")),
            _hang("shell"),
            calls(tool_call("dangerous", "danger", value=1)),
            # The approval resumes the continued turn, which then starts a subagent of its own.
            calls(tool_call("run_subagent", "nested", task="Give a weather summary.", agent_name="helper")),
            answer("Continued"),
        )
        helper = conversation.agents.models["helper"] = ScriptedModel([answer("Sunny")])
        # The card is asked for after the restart, over no journal: the first process's is closed by then.
        cards = JobApprovalCards(asyncio.get_running_loop().create_future())
        cards.decision.set_result(BackgroundApprovalDecision("approved", None))
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        try:
            record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
            await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
            await conversation.restart()
            await wait_for_status(conversation.runtime, job_id, "completed")
            assert "contents of a" in str(_sent(conversation.agents.models["code"].requests[2])[-1][1])
            [request] = helper.requests
            [sent] = [str(content) for role, content, _call_id in _sent(request) if role == "user"]
            assert "Give a weather summary." in sent
            # Nothing the nested agent is sent, its system messages included, holds the continued turn's prompt.
            everything = "\n".join(str(message.content) for message in request.messages)
            assert SUBAGENT_RESTART_CONTINUATION_PROMPT not in everything
            assert "contents of a" not in everything
        finally:
            await conversation.close()


@pytest.mark.asyncio
async def test_a_continued_subagents_call_waits_for_its_own_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An approval is of one child turn's call, so a continued turn that reuses the call's ID asks again.

    The job keeps its ID over the continuation, so its cards name the child turn as well as the call.
    """
    rule = ApprovalRuleConfig(match="dangerous", action="require_approval")
    config = delegating_config(child_tools=[PROBE_TOOL], rules=[rule])
    asked: list[CallKey] = []
    did: list[int] = []
    asked_again = asyncio.Event()
    request_approval = approval_manager.ApprovalManager.request_background_approval

    async def request(self: object, *, origin: BackgroundScriptToolOrigin, **kwargs: object) -> object:
        asked.append(CallKey.detached(origin.run_id, origin.call_id))
        return await request_approval(self, origin=origin, **kwargs)

    async def decide(manager: approval_manager.ApprovalManager, status: str) -> None:
        metadata = ApprovalDecisionMetadata(resolved_by=DELEGATING_REQUESTER)
        await manager.cards.approvals.resolve_approval_call(
            asked[-1],
            requested_status=status,
            reason=None,
            metadata=metadata,
        )

    async def deliver(manager: approval_manager.ApprovalManager, _delivery_ids: object) -> None:
        # The requester approves the first card only.
        if len(asked) == 1:
            await decide(manager, "approved")
        else:
            asked_again.set()

    async def prepare(_room_id: str, _thread_id: str | None, payload: object, _sender_entity: str) -> object:
        return payload

    with registered_probe_tools() as probe:
        ran = probe.dangerous

        async def dangerous(self: object, value: int) -> str:
            did.append(value)
            return await ran(self, value)

        dangerous.__doc__ = ran.__doc__
        monkeypatch.setattr(probe, "dangerous", dangerous)
        conversation = _Conversation(tmp_path, monkeypatch, config=config)
        await conversation.open(
            calls(tool_call("dangerous", "reused", value=1)),
            _hang("shell"),
            calls(tool_call("dangerous", "reused", value=2)),
            answer("Continued"),
        )

        def store() -> approval_manager.ApprovalManager:
            # Over the current process's journal, which a crash replaces.
            cards = conversation.runtime.journal.principal("router@test")
            return approval_manager_for_test(conversation.paths, cards=cards, prepare_approval_event=prepare)

        monkeypatch.setattr(approval_manager.ApprovalManager, "request_background_approval", request)
        monkeypatch.setattr(approval_manager.ApprovalManager, "_publish_reserved_cards", deliver)
        monkeypatch.setattr(approval_manager, "get_approval_store", store)
        try:
            reply = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            job_id = json.loads(str(answer_of(reply, "first").content))["job_id"]
            await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
            await conversation.kill(settle=False)
            await asyncio.wait_for(asked_again.wait(), JOB_TEST_TIMEOUT)
            assert (await conversation.job(job_id)).status == "awaiting_approval"
            first, second = asked
            assert first != second
            assert did == [1]
            await decide(store(), "denied")
            await asyncio.wait_for(wait_for_status(conversation.runtime, job_id, "completed"), JOB_TEST_TIMEOUT)
            assert did == [1]
        finally:
            await conversation.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["approved", "denied"])
async def test_a_crash_in_a_resumed_batch_keeps_what_its_earlier_calls_did(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first: str,
) -> None:
    """A crash in a later approved call of one batch keeps the earlier call's result, or its denial, as recorded.

    Only the call that was running is answered as interrupted, so the child neither repeats what took effect nor
    takes a call its requester refused for one that may have run.
    """
    rules = [ApprovalRuleConfig(match=name, action="require_approval") for name in ("dangerous", "run_shell_command")]
    config = delegating_config(child_tools=[PROBE_TOOL], rules=rules)
    batch = calls(tool_call("dangerous", "first-call", value=1), tool_call("run_shell_command", "second-call", cmd="x"))

    class Cards:
        transport = FakeApprovalTransport()

        async def request_background_approval(self, *, tool_name: str, **_kwargs: object) -> BackgroundApprovalDecision:
            if tool_name == "dangerous" and first == "denied":
                return BackgroundApprovalDecision("denied", "Requester said do not run.")
            return BackgroundApprovalDecision("approved", None)

    with registered_probe_tools() as probe:
        conversation = _Conversation(tmp_path, monkeypatch, config=config)
        await conversation.open(batch, answer("Continued"))
        monkeypatch.setattr(approval_manager, "get_approval_store", Cards)
        try:
            record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
            await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
            await conversation.kill(settle=False)
            await wait_for_status(conversation.runtime, job_id, "completed")
            _cut_short, continued = conversation.agents.models["code"].requests
            answers = {call_id: content for role, content, call_id in _sent(continued) if role == "tool"}
            assert answers == {
                "first-call": "did 1" if first == "approved" else "Requester said do not run.",
                "second-call": INTERRUPTED_CALL_RESULT,
            }
        finally:
            await conversation.close()


@pytest.mark.asyncio
@_STOPS
async def test_a_subagent_stopped_before_its_first_call_is_sent_its_task_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """A turn that called no tool left nothing in the child's history, so its continuation starts from its task."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, answer("Fresh answer"))
    try:
        record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
        job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        await _stop(conversation, stop)
        await wait_for_status(conversation.runtime, job_id, "completed")
        assert str((await conversation.job(job_id)).result).startswith("Fresh answer")
        _first, again = conversation.agents.models["code"].requests
        [(role, prompt, _call_id)] = _sent(again)
        assert role == "user"
        assert "Report" in str(prompt)
        assert SUBAGENT_RESTART_CONTINUATION_PROMPT not in str(prompt)
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_continued_subagent_writes_its_answer_where_its_call_asked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The output file a subagent call named is saved with its job, so its continuation's answer lands there."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, answer("Continued report"))
    delegate = tool_call(
        "run_subagent",
        "first",
        task="Report",
        agent_name="code",
        background_after=0,
        mindroom_output_path="report.txt",
    )
    try:
        record = await conversation.reply(calls(delegate), answer("Parent free"))
        job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        await conversation.restart()
        await wait_for_status(conversation.runtime, job_id, "completed")
        receipt = json.loads(str((await conversation.job(job_id)).result))["mindroom_tool_output"]
        assert receipt["status"] == "saved_to_file"
        workspace = resolve_agent_runtime("leader", conversation.config, conversation.paths, _IDENTITY).workspace.root
        assert "Continued report" in (workspace / receipt["path"]).read_text()
    finally:
        await conversation.close()


async def _only_job(conversation: _Conversation) -> BackgroundJob:
    [job] = conversation.runtime.retained_jobs()
    return job


async def _working_job_of(conversation: _Conversation, reply: _Reply, started: asyncio.Event) -> str:
    """Start a subagent job from ``reply`` that works on after the reply's call returned; return the job's ID."""
    record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
    job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
    await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
    assert (await conversation.job(job_id)).reply_id == reply.span.reply_id
    return job_id


@pytest.mark.asyncio
@pytest.mark.parametrize("applied", [True, False])
@pytest.mark.parametrize("stop", ["restart", "crash"])
async def test_a_stopped_replys_subagent_is_not_continued_after_a_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    applied: bool,
    stop: str,
) -> None:
    """A Stop of the reply that started a working subagent keeps it working, and no restart continues it.

    The reply's record decides: it holds the Stop even when the process died before it applied the Stop to the job.
    The job's result says its user stopped it, whether the shutdown or the next start's recovery ends it, so the
    parent that reads it does not continue the child itself.
    """
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, answer("Never"))
    try:
        async with _replying(conversation) as reply:
            job_id = await _working_job_of(conversation, reply, started)
            await reply.stop(applied=applied)
            assert (await conversation.job(job_id)).status == "running"
        await _stop(conversation, stop)
        job = await conversation.job(job_id)
        assert (job.status, job.result) == ("interrupted", _REPLY_STOPPED_REASON)
        assert len(conversation.agents.models["code"].requests) == 1
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_stop_that_arrives_while_the_process_shuts_down_ends_the_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Stop the runtime receives after its shutdown began still wins over keeping the job for the next start."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, answer("Never"))
    try:
        async with _replying(conversation) as reply:
            job_id = await _working_job_of(conversation, reply, started)
            runtime = conversation.runtime
            quiescing = asyncio.ensure_future(runtime.quiesce())
            await asyncio.sleep(0)
            assert runtime._shutdown_task is not None
            await runtime.cancel_stopped_reply(reply.span.reply_id)
            await quiescing
        saved = (await saved_jobs(tmp_path))[job_id]
        assert (saved.status, saved.result) == ("interrupted", _REPLY_STOPPED_REASON)
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_stop_after_a_restart_reaches_the_continued_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job a restart continued still belongs to its reply: a Stop of it ends the wait, or the next continuation."""
    started, held = _held_child()
    continued, held_again = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, held_again, answer("Never"))
    try:
        async with _replying(conversation) as reply:
            job_id = await _working_job_of(conversation, reply, started)
        await conversation.restart()
        await asyncio.wait_for(continued.wait(), JOB_TEST_TIMEOUT)
        await reply.stop()
        assert (await conversation.job(job_id)).status == "running"
        assert conversation.runtime._entries[job_id].control.reply_stopped
        await conversation.kill(settle=False)
        job = await conversation.job(job_id)
        assert (job.status, job.result, job.adapter["restart_continuations"]) == (
            "interrupted",
            _REPLY_STOPPED_REASON,
            1,
        )
        assert len(conversation.agents.models["code"].requests) == 2
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_stop_ends_a_job_that_waits_to_continue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Stop settles a waiting job without needing a bot or another worker pass, and survives a restart."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, answer("Never"))
    try:
        async with _replying(conversation) as reply:
            job_id = await _working_job_of(conversation, reply, started)
        await conversation.restart(continue_jobs=False)
        assert [job.job_id for job in conversation.runtime.awaiting_continuation()] == [job_id]
        await reply.stop()
        job = await conversation.job(job_id)
        assert (job.status, job.result) == ("interrupted", _REPLY_STOPPED_REASON)
        await conversation.restart()
        job = await conversation.job(job_id)
        assert (job.status, job.result) == ("interrupted", _REPLY_STOPPED_REASON)
        assert len(conversation.agents.models["code"].requests) == 1
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_stop_while_a_continuation_launches_has_the_effect_it_has_on_a_working_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Stop that lands once the launch began leaves the job working, refused its next approval, as before a restart.

    The job carries the Stop in memory and its reply's record keeps it, so the next restart does not continue the job.
    """
    started, held = _held_child()
    continued, held_again = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, held_again, answer("Never"))
    saving, saved = asyncio.Event(), asyncio.Event()

    async def hold(row: dict, _payload: object) -> None:
        if not saving.is_set() and row["adapter"].get("restart_continuations") == 1:
            saving.set()
            await saved.wait()

    try:
        async with _replying(conversation) as reply:
            job_id = await _working_job_of(conversation, reply, started)
        await conversation.runtime.shutdown()
        await conversation._start_runtime()
        await conversation.runtime.recover()
        with monkeypatch.context() as patch:
            intercept_job_saves(patch, before=hold)
            launching = asyncio.create_task(conversation.continue_stopped())
            await asyncio.wait_for(saving.wait(), JOB_TEST_TIMEOUT)
            stopping = asyncio.create_task(reply.stop())
            entry = conversation.runtime._entries[job_id]
            try:
                async with asyncio.timeout(JOB_TEST_TIMEOUT):
                    # The Stop marks the job without an event to wait for.
                    while not entry.control.reply_stopped:
                        if stopping.done():
                            # A Stop that failed reports its own error; one that ended had to mark the job first.
                            stopping.result()
                            pytest.fail("The Stop ended without marking its reply's job")
                        await asyncio.sleep(0)
                assert entry.task is None
            finally:
                # A failed check still releases the held save, and neither task is left pending.
                saved.set()
                outcomes = await asyncio.gather(launching, stopping, return_exceptions=True)
            for outcome in outcomes:
                if isinstance(outcome, BaseException):
                    raise outcome
        await asyncio.wait_for(continued.wait(), JOB_TEST_TIMEOUT)
        assert (await conversation.job(job_id)).status == "running"
        assert conversation.runtime._entries[job_id].control.reply_stopped
        await conversation.kill(settle=False)
        job = await conversation.job(job_id)
        assert (job.status, job.result, job.adapter["restart_continuations"]) == (
            "interrupted",
            _REPLY_STOPPED_REASON,
            1,
        )
        assert len(conversation.agents.models["code"].requests) == 2
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_stopped_job_rechecks_access_after_saving_its_continuation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Losing resolved access during the adapter save leaves the job waiting, without dispatching its turn."""
    started, held = _held_child()
    grant: JobGrant = "allowed"
    conversation = _Conversation(tmp_path, monkeypatch, grant=lambda _: grant)
    await conversation.open(held, answer("Continued after access resolved"))
    try:
        async with _replying(conversation) as reply:
            job_id = await _working_job_of(conversation, reply, started)
        await conversation.restart(continue_jobs=False)

        def access_pending(row: dict, _payload: object) -> None:
            nonlocal grant
            if row["adapter"].get("restart_continuations") == 1:
                grant = "pending"

        with monkeypatch.context() as patch:
            intercept_job_saves(patch, before=access_pending)
            await conversation.continue_stopped()
        assert grant == "pending"
        assert [job.job_id for job in conversation.runtime.awaiting_continuation()] == [job_id]
        assert "restart_continuations" not in (await saved_jobs(tmp_path))[job_id].adapter
        assert len(conversation.agents.models["code"].requests) == 1

        grant = "allowed"
        await conversation.continue_stopped()
        await wait_for_status(conversation.runtime, job_id, "completed")
        assert len(conversation.agents.models["code"].requests) == 2
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_stop_before_the_job_began_does_not_end_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A reply stopped and then regenerated keeps its earlier Stop on record, which its later jobs are not judged by."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, answer("Regenerated answer"))
    principal = conversation.runtime.journal.principal(JOB_BOT_PRINCIPAL)
    sources = ResponseSources(pending_event_ids=("$source",), logical_source_event_ids=("$source",))
    finished = await seed_finished_reply(
        principal,
        "$answer",
        sources=sources,
        room_id="!room:example.org",
        thread_id=None,
    )
    assert await principal.replies.stop(finished.reply_id, receipt_order=1, now_ns=time.time_ns()) is not None
    try:
        async with _replying(conversation, regenerates="$answer") as reply:
            assert reply.span.reply_id == finished.reply_id
            job_id = await _working_job_of(conversation, reply, started)
            assert (await conversation.job(job_id)).reply_stop_order == 1
        await conversation.restart()
        await wait_for_status(conversation.runtime, job_id, "completed")
        assert str((await conversation.job(job_id)).result).startswith("Regenerated answer")
    finally:
        await conversation.close()


@pytest.mark.asyncio
@_STOPS
async def test_a_subagent_awaiting_approval_is_not_continued_after_a_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """A restart denies the card a child waited on, so its job ends instead of asking again or going on without it."""
    conversation = _Conversation(tmp_path, monkeypatch)
    with registered_report_tool() as reports:
        await conversation.open(calls(tool_call("write_report", "write-once")), answer("Never"))
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), conversation.runtime.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        try:
            record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
            await asyncio.wait_for(cards.posted.wait(), JOB_TEST_TIMEOUT)
            await _stop(conversation, stop)
            job = await conversation.job(job_id)
            assert (job.status, job.result) == ("interrupted", RESTART_INTERRUPTION_REASON)
            [(run_id, call_id, _tool)] = cards.requested
            assert await saved_job_card_decision(tmp_path, run_id, call_id) is not None
            assert reports.written == []
            assert len(conversation.agents.models["code"].requests) == 1
        finally:
            cards.decision.cancel()
            await conversation.close()


@pytest.mark.asyncio
async def test_a_stopped_replys_subagent_that_awaited_approval_says_its_user_stopped_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A crash between a Stop's record and its effects leaves a waiting child's job: it ends as its user's Stop does."""
    conversation = _Conversation(tmp_path, monkeypatch)
    with registered_report_tool() as reports:
        await conversation.open(calls(tool_call("write_report", "write-once")), answer("Never"))
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), conversation.runtime.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        try:
            async with _replying(conversation) as reply:
                record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
                job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
                await asyncio.wait_for(cards.posted.wait(), JOB_TEST_TIMEOUT)
                await reply.stop(applied=False)
                assert (await conversation.job(job_id)).status == "awaiting_approval"
            await conversation.kill(settle=False)
            job = await conversation.job(job_id)
            assert (job.status, job.result) == ("interrupted", _REPLY_STOPPED_REASON)
            assert reports.written == []
        finally:
            cards.decision.cancel()
            await conversation.close()


@pytest.mark.asyncio
@_STOPS
async def test_a_subagent_waiting_for_a_person_is_not_continued_after_a_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """A child whose call waits for a human decision, as a secret request does, ends however the process stops.

    Unwinding the wait must not leave the job saved as working, which the next start would continue.
    """
    with registered_probe_tools() as probe:
        conversation = _Conversation(tmp_path, monkeypatch, config=delegating_config(child_tools=[PROBE_TOOL]))
        waiting = asyncio.Event()

        async def run_shell_command(_self: object, cmd: str) -> str:
            """Wait for a person.

            Args:
                cmd: The command.

            """
            del cmd
            job_id = current_job_id()
            assert job_id is not None
            async with conversation.runtime.human_decision_wait(job_id, kind="secret"):
                waiting.set()
                await asyncio.Event().wait()
            return "never"

        monkeypatch.setattr(probe, "run_shell_command", run_shell_command)
        await conversation.open(_hang("ask"), answer("Never"))
        try:
            record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
            await asyncio.wait_for(waiting.wait(), JOB_TEST_TIMEOUT)
            assert (await conversation.job(job_id)).status == "awaiting_approval"
            await _stop(conversation, stop)
            job = await conversation.job(job_id)
            assert (job.status, job.result) == ("interrupted", RESTART_INTERRUPTION_REASON)
            assert len(conversation.agents.models["code"].requests) == 1
        finally:
            await conversation.close()


@pytest.mark.asyncio
async def test_a_manual_follow_up_stopped_before_it_reserved_its_turn_is_not_continued_as_the_turn_before_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a continuation the job itself saved may start from the turn before its child's: a follow-up's may not."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, answer("Wrong task ran"))
    reserving = asyncio.Event()

    async def never_reserve(*_args: object, **_kwargs: object) -> None:
        reserving.set()
        await asyncio.Event().wait()

    try:
        async with _replying(conversation) as reply:
            await _working_job_of(conversation, reply, started)
            await reply.stop()
        await conversation.restart()
        with monkeypatch.context() as patched:
            patched.setattr(delegation_execution, "reserve_child_turn", never_reserve)
            follow_up = tool_call(
                "continue_subagent",
                "next",
                subagent_id=(await _only_job(conversation)).adapter["child"]["subagent_id"],
                message="DIFFERENT TASK",
                background_after=0,
            )
            record = await conversation.reply(calls(follow_up), answer("Parent free"))
            # A follow-up's handle is followed by the note that names its subagent.
            job_id = json.JSONDecoder().raw_decode(str(answer_of(record, "next").content))[0]["job_id"]
            await asyncio.wait_for(reserving.wait(), JOB_TEST_TIMEOUT)
            with capture_logs() as logs:
                await conversation.restart()
        job = await conversation.job(job_id)
        assert (job.status, job.adapter["child"]["task"]) == ("interrupted", "DIFFERENT TASK")
        assert _declined(logs) == [(job_id, "its subagent is on another turn than the one the job ran")]
        assert len(conversation.agents.models["code"].requests) == 1
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_subagent_is_busy_while_its_job_has_yet_to_reserve_the_continuation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job that continues holds its subagent before the continuation's turn is on the handle: a follow-up waits."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, answer("Continued"), answer("Manual turn ran"))
    reserve, reserving, release = reserve_child_turn, asyncio.Event(), asyncio.Event()

    async def reserve_late(*args: object, **kwargs: object) -> None:
        reserving.set()
        await release.wait()
        await reserve(*args, **kwargs)

    try:
        record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
        handle = json.loads(str(answer_of(record, "first").content))
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        monkeypatch.setattr(delegation_execution, "reserve_child_turn", reserve_late)
        await conversation.restart()
        await asyncio.wait_for(reserving.wait(), JOB_TEST_TIMEOUT)
        follow_up = tool_call("continue_subagent", "manual", subagent_id=handle["subagent_id"], message="Manual")
        manual = await conversation.reply(calls(follow_up), answer("Parent done"))
        assert SUBAGENT_BUSY in str(answer_of(manual, "manual").content)
        release.set()
        await wait_for_status(conversation.runtime, handle["job_id"], "completed")
        assert str((await conversation.job(handle["job_id"])).result).startswith("Continued")
    finally:
        release.set()
        await conversation.close()


@pytest.mark.asyncio
async def test_a_subagent_waiting_on_a_nested_job_can_resume_after_a_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restart interrupts the nested job even when its lead was still waiting for the start call."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch, _swarm_config())
    await conversation.open(
        calls(_spawn("research")),
        calls(tool_call("job", "collect", action="collect")),
        answer("Continued"),
    )
    _script(conversation, research=ScriptedModel([held]))
    try:
        record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
        job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
        async with asyncio.timeout(JOB_TEST_TIMEOUT):
            await started.wait()
            await conversation.restart()
            ending = await conversation.runtime.wait(job_id, owner=_IDENTITY, depth=0)
            await conversation.runtime.release_wait(job_id, ending.claim)
        assert ending.job.status == "completed", ending.job.result
        child = _child_job(conversation, "research")
        assert child.status == "interrupted"
        assert delegation_child(child).subagent_id in _request_text(conversation, "code")
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_subagent_that_restarts_keep_cutting_short_stops_continuing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The third restart of one job ends it interrupted, in case continuing it is what stops the process."""
    with registered_probe_tools() as probe:
        conversation = _Conversation(tmp_path, monkeypatch, config=delegating_config(child_tools=[PROBE_TOOL]))
        await conversation.open(_hang("one"), _hang("two"), _hang("three"), answer("Never"))
        try:
            record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
            for continuations in (1, 2):
                await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
                probe.running.clear()
                await conversation.restart()
                job = await conversation.job(job_id)
                assert (job.status, job.adapter["restart_continuations"]) == ("running", continuations)
            await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
            with capture_logs() as logs:
                await conversation.restart()
            job = await conversation.job(job_id)
            assert (job.status, job.result) == ("interrupted", RESTART_INTERRUPTION_REASON)
            assert _declined(logs) == [(job_id, "restarts already cut it short 3 times")]
            assert len(conversation.agents.models["code"].requests) == 3
        finally:
            await conversation.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("veto", [False, True], ids=["copy-fails", "hook-veto"])
async def test_fork_job_does_not_leave_history_if_it_cannot_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    veto: bool,
) -> None:
    """A veto saves nothing, and a failed save runs the after hook and ends the job cleanly."""
    conversation = _Conversation(tmp_path, monkeypatch)
    conversation.config.models["default"] = ModelConfig(provider="openai", id="test-source")
    await conversation.open(answer("Source evidence"), answer("More evidence"))
    try:
        source = await conversation.reply(_delegate("source"), answer("Source ready"))
        subagent_id = subagent_id_from_result(answer_of(source, "source").content)
        follow_up = tool_call("continue_subagent", "next", subagent_id=subagent_id, message="Find more")
        await conversation.reply(calls(follow_up), answer("Source done"))
        write = conversation_store._write_run
        seed_writes = []

        def refuse_second(*args: Any, **kwargs: Any) -> object:  # noqa: ANN401 - forward the storage writer's arguments
            session_id = args[2]
            if session_id.startswith("delegate:"):
                seed_writes.append(session_id)
                if len(seed_writes) == 2:
                    msg = "test second seed write failure"
                    raise sqlite3.OperationalError(msg)
            return write(*args, **kwargs)

        monkeypatch.setattr(conversation_store, "_write_run", refuse_second)
        after = AsyncMock(wraps=hooks_after_delegation)
        monkeypatch.setattr(delegation_execution, "after_delegation", after)
        if veto:

            async def block(**kwargs: Any) -> _DelegationHookState:  # noqa: ANN401 - forward the hook's argument map
                state = await hooks_before_delegation(**kwargs)
                state.blocked_result = "Fork vetoed."
                return state

            monkeypatch.setattr(delegation_execution, "before_delegation", block)
        fork = tool_call(
            "run_subagent",
            "fork",
            task="Branch",
            agent_name="code",
            fork_of=subagent_id,
            background_after=0,
        )
        response = await conversation.reply(calls(fork), answer("Parent done"))
        payload = str(answer_of(response, "fork").content)
        # A fast failure may reach the parent directly rather than releasing its wait with an ID.
        [job] = [
            job for job in conversation.runtime.retained_jobs() if delegation_child(job).subagent_id != subagent_id
        ]
        await wait_for_status(conversation.runtime, job.job_id, "failed")
        job = await conversation.job(job.job_id)
        assert job.result == ("Fork vetoed." if veto else "Cannot fork: could not save the copied history.")
        assert job.job_id in payload or job.result in payload
        after.assert_awaited_once()
        child = delegation_child(job)
        assert seed_writes == ([] if veto else [child.session_id, child.session_id])
        store = open_child_storage(conversation.config, conversation.paths, child_execution_identity(child))
        assert store.load_session(child.session_id) is None
        assert len(conversation.agents.models["code"].requests) == 2
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_fork_history_is_durable_when_the_job_first_reserves_its_handle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A crash just after reservation can continue the job, but only with its copied history."""
    conversation = _Conversation(tmp_path, monkeypatch)
    conversation.config.models["default"] = ModelConfig(provider="openai", id="test-source")
    conversation.config.models["other"] = ModelConfig(provider="anthropic", id="test-branch")
    caller = conversation.config.agents["leader"]
    caller.allowed_subagent_models = ["default"]
    await conversation.open(answer("Source evidence"), answer("After restart"), answer("Switched"))
    reserved = asyncio.Event()
    copied = []

    async def stop_after_reservation(
        child: DelegationChild,
        *,
        owner: ToolExecutionIdentity,
        runtime_paths: RuntimePaths,
    ) -> None:
        await reserve_child_turn(child, owner=owner, runtime_paths=runtime_paths)
        store = open_child_storage(conversation.config, conversation.paths, child_execution_identity(child))
        copied.extend(
            m.content for run in store.list_runs(child.session_id) for m in run.messages if m.role == "assistant"
        )
        reserved.set()
        await asyncio.Event().wait()

    try:
        source = await conversation.reply(_delegate("source"), answer("Source ready"))
        subagent_id = subagent_id_from_result(answer_of(source, "source").content)
        with monkeypatch.context() as patch:
            patch.setattr(delegation_execution, "reserve_child_turn", stop_after_reservation)
            fork_call = tool_call(
                "run_subagent",
                "fork",
                task="Use the evidence",
                agent_name="code",
                fork_of=subagent_id,
                background_after=0,
            )
            fork = await conversation.reply(calls(fork_call), answer("Fork launched"))
            job_id = json.loads(str(answer_of(fork, "fork").content))["job_id"]
            await asyncio.wait_for(reserved.wait(), JOB_TEST_TIMEOUT)
            assert copied == ["Source evidence"]
        await conversation.kill(settle=False)
        await wait_for_status(conversation.runtime, job_id, "completed")
        job = await conversation.job(job_id)
        assert str(job.result).startswith("After restart")
        assert job.adapter["restart_continuations"] == 1
        request = conversation.agents.models["code"].requests[-1]
        assert [m.content for m in request.messages if m.role == "assistant"] == ["Source evidence"]
        follow = calls(
            tool_call(
                "continue_subagent",
                "switch",
                subagent_id=job.adapter["child"]["subagent_id"],
                message="Switch",
                model="other",
            ),
        )
        denied = await conversation.reply(follow, answer("Denied"))
        assert "model is not allowed" in str(answer_of(denied, "switch").content)
        assert len(conversation.agents.models["code"].requests) == 2
        caller.allowed_subagent_models = ["default", "other"]
        switched = await conversation.reply(follow, answer("Allowed"))
        assert "Switched" in str(answer_of(switched, "switch").content)
        assert "other" in conversation.agents.built_models
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_restart_before_the_continuation_reserved_its_turn_continues_the_job_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second restart finds a saved continuation that never ran and prepares another from the same settled turn."""
    reserving = asyncio.Event()

    async def never_reserve(*_args: object, **_kwargs: object) -> None:
        reserving.set()
        await asyncio.Event().wait()

    with registered_probe_tools() as probe:
        conversation = _Conversation(tmp_path, monkeypatch, config=delegating_config(child_tools=[PROBE_TOOL]))
        await conversation.open(_hang("shell"), answer("Continued once"))
        try:
            record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
            job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
            await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
            cut_short = delegation_child(await conversation.job(job_id))
            with monkeypatch.context() as patch:
                patch.setattr(delegation_execution, "reserve_child_turn", never_reserve)
                await conversation.restart()
                await asyncio.wait_for(reserving.wait(), JOB_TEST_TIMEOUT)
            prepared = delegation_child((await saved_jobs(tmp_path))[job_id])
            assert prepared.previous_delegation_id == cut_short.delegation_id
            await conversation.restart()
            await wait_for_status(conversation.runtime, job_id, "completed")
            job = await conversation.job(job_id)
            assert str(job.result).startswith("Continued once")
            assert job.adapter["restart_continuations"] == 2
            continued = delegation_child(job)
            assert continued.delegation_id != prepared.delegation_id
            assert continued.previous_delegation_id == cut_short.delegation_id
            assert len(conversation.agents.models["code"].requests) == 2
        finally:
            await conversation.close()


@pytest.mark.asyncio
async def test_the_turn_that_started_a_continued_subagent_is_told_it_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn the restart cut short while it waited holds no handle of its job, so its job note names the running job.

    The job never ended, so no reply hears of an ended job, and a turn that did not start it is told nothing.
    """
    with registered_probe_tools() as probe:
        conversation = _Conversation(tmp_path, monkeypatch, config=delegating_config(child_tools=[PROBE_TOOL]))
        await conversation.open(_hang("one"), _hang("two"), answer("Never"))
        try:
            waiting = asyncio.create_task(conversation.reply(_delegate("first"), answer("Never")))
            await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
            probe.running.clear()
            waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)
            await conversation.restart()
            await asyncio.wait_for(probe.running.wait(), JOB_TEST_TIMEOUT)
            [job] = conversation.runtime.retained_jobs()
            assert job.status == "running"
            assert await conversation.runtime.ended_jobs(_KEY) == ()
            context = _delegate_runtime_context(conversation.config, conversation.paths, execution_identity=_IDENTITY)
            with tool_runtime_context(replace(context, membership_turn_id="$turn1")), job_notice_context(JobNotices()):
                [note] = await turn_start_job_context_messages()
            assert note.meta.runtime_event == "handoff"
            assert f"`{job.job_id}` (code subagent) running\n{BACKGROUND_JOBS_CONTINUED_NOTICE}" in str(note.content)
            with tool_runtime_context(replace(context, membership_turn_id="$turn2")), job_notice_context(JobNotices()):
                assert await turn_start_job_context_messages() == ()
            # A job whose requester's access is unresolved or gone is named to nobody.
            conversation.allowed = False
            with tool_runtime_context(replace(context, membership_turn_id="$turn1")), job_notice_context(JobNotices()):
                assert await turn_start_job_context_messages() == ()
        finally:
            await conversation.close()


@pytest.mark.asyncio
async def test_a_job_that_ends_while_the_turn_note_is_read_is_still_named(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The note reads the continuing jobs and the ended ones apart; a job that ends in between is in one of them."""
    started, held = _held_child()
    continued, finish = asyncio.Event(), asyncio.Event()

    async def hold_again() -> None:
        continued.set()
        await finish.wait()

    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, [Await(hold_again), *answer("Real answer")])
    try:
        record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
        job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        await conversation.restart()
        await asyncio.wait_for(continued.wait(), JOB_TEST_TIMEOUT)
        runtime = conversation.runtime
        ended_jobs = runtime.ended_jobs

        async def ended_then_the_job_ends(key: ConversationKey) -> tuple[BackgroundJob, ...]:
            ended = await ended_jobs(key)
            finish.set()
            await wait_for_status(runtime, job_id, "completed")
            return ended

        monkeypatch.setattr(runtime, "ended_jobs", ended_then_the_job_ends)
        context = _delegate_runtime_context(conversation.config, conversation.paths, execution_identity=_IDENTITY)
        with tool_runtime_context(replace(context, membership_turn_id="$turn1")), job_notice_context(JobNotices()):
            [note] = await turn_start_job_context_messages()
        assert f"`{job_id}` (code subagent) " in str(note.content)
    finally:
        finish.set()
        await conversation.close()


@pytest.mark.asyncio
async def test_a_stopped_subagent_waits_for_its_bots_first_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job waits, still running, while its bot has no client or has not completed its first sync.

    Until its first sync a bot has not seen the rooms it left while it was down, and room membership is unknown.
    """
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    config = conversation.config
    await conversation.open(held, answer("Later"))
    try:
        record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
        job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        await conversation.runtime.shutdown()
        await conversation._start_runtime()
        await conversation.runtime.recover()
        context = _delegate_runtime_context(conversation.config, conversation.paths, execution_identity=_IDENTITY)
        runtime, paths = conversation.runtime, conversation.paths
        for bot in ({"context": None}, {"context": context, "synced": False}):
            await continue_stopped_jobs(runtime, config, paths, **bot)
            assert [job.job_id for job in runtime.awaiting_continuation()] == [job_id]
            assert (await conversation.job(job_id)).status == "running"
        assert len(conversation.agents.models["code"].requests) == 1
        await continue_stopped_jobs(runtime, config, paths, context)
        await wait_for_status(conversation.runtime, job_id, "completed")
        assert str((await conversation.job(job_id)).result).startswith("Later")
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_stopped_subagent_whose_bot_cannot_start_ends_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bot whose start failed for good never continues its job, so the job ends as a restart ended it before."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, answer("Never"))
    try:
        record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
        job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        await conversation.runtime.shutdown()
        await conversation._start_runtime()
        await conversation.runtime.recover()
        with capture_logs() as logs:
            await continue_stopped_jobs(
                conversation.runtime,
                conversation.config,
                conversation.paths,
                None,
                unavailable=True,
            )
        job = await conversation.job(job_id)
        assert (job.status, job.result) == ("interrupted", RESTART_INTERRUPTION_REASON)
        assert _declined(logs) == [(job_id, "the bot of 'leader' could not start")]
        assert len(conversation.agents.models["code"].requests) == 1
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_stopped_subagent_whose_bot_left_the_room_ends_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bot that completed its first sync and is not in the job's room left it, so the job ends and never runs."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, answer("Never"))
    try:
        record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
        job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        await conversation.runtime.shutdown()
        await conversation._start_runtime()
        await conversation.runtime.recover()
        context = _delegate_runtime_context(conversation.config, conversation.paths, execution_identity=_IDENTITY)
        with capture_logs() as logs:
            await continue_stopped_jobs(
                conversation.runtime,
                conversation.config,
                conversation.paths,
                context,
                joined=False,
            )
        job = await conversation.job(job_id)
        assert (job.status, job.result) == ("interrupted", RESTART_INTERRUPTION_REASON)
        assert _declined(logs) == [(job_id, "the bot of 'leader' is no longer in the job's room")]
        assert len(conversation.agents.models["code"].requests) == 1
    finally:
        await conversation.close()


@pytest.mark.parametrize("state", ["omitted", "cached", "unretained", "departed", "invited", "reload", "locked-reload"])
@pytest.mark.asyncio
async def test_a_stopped_subagent_requires_current_sliding_room_state(  # noqa: C901, PLR0912, PLR0915 - one restart and room recovery.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
) -> None:
    """A restarted job needs an observed joined room, not a restored cache, invite, or an old bot's roster."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    conversation.config.matrix_sync = MatrixSyncConfig(mode="sliding")
    await conversation.open(held, answer("Recovered once"))
    room_id = _IDENTITY.room_id
    assert room_id is not None
    own_id = "@leader:test"
    room = nio.MatrixRoom(room_id, own_id)
    try:
        async with _replying(conversation) as reply:
            job_id = await _working_job_of(conversation, reply, started)
        await conversation.restart(continue_jobs=False)
        runtime = conversation.runtime
        context = _delegate_runtime_context(conversation.config, conversation.paths, execution_identity=_IDENTITY)
        coordinator = stopped_job_coordinator(runtime, conversation.config, conversation.paths, context)
        bot = coordinator.bot_provider("leader")
        assert bot is not None
        assert bot.client is not None
        bot.client.rooms = {room_id: room} if state in {"cached", "departed"} else {}
        bot.client.invited_rooms = {room_id: nio.MatrixInvitedRoom(room_id, own_id)} if state == "invited" else {}
        joined_ids = frozenset({room_id})
        subscription = AsyncMock()
        joined = AsyncMock(return_value=joined_ids if state in {"cached", "unretained"} else None)
        monkeypatch.setattr(bot, "ensure_sliding_room_subscription", subscription)
        monkeypatch.setattr(bot, "has_initial_room_state", AsyncMock(return_value=False))
        bot.observed_sliding_join.return_value = False
        monkeypatch.setattr(bot, "is_room_retained", AsyncMock(return_value=state != "unretained"))
        monkeypatch.setattr(bot, "current_joined_room_ids", joined)

        if state in {"reload", "locked-reload"}:
            replacement = stopped_job_coordinator(
                runtime,
                conversation.config,
                conversation.paths,
                context,
                synced=state == "locked-reload",
            )
            if state == "locked-reload":
                new_bot = replacement.bot_provider("leader")
                assert new_bot is not None
                assert new_bot.client is not None
                new_bot.client.rooms = {room_id: room}
                new_bot.observed_sliding_join.return_value = True

            async def before_reload() -> frozenset[str]:
                coordinator.bot_provider = replacement.bot_provider
                return frozenset()  # This bot's negative membership result must not settle the replacement's job.

            if state == "reload":
                joined.side_effect = before_reload
            else:
                joined.return_value = frozenset()
        elif state in {"departed", "invited"}:
            joined.return_value = frozenset()

        async def consume_roster() -> None:
            await coordinator._continue_stopped_jobs(runtime)
            await asyncio.gather(*coordinator._room_roster_probes.values())
            await coordinator._continue_stopped_jobs(runtime)
            await asyncio.gather(*coordinator._room_retention_probes.values())

        if state == "locked-reload":
            settling = asyncio.Event()
            settle = runtime.continue_stopped

            async def enter_runtime(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401 - forward the runtime call.
                settling.set()
                await settle(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(runtime, "continue_stopped", enter_runtime)
                async with runtime._lock:
                    reconcile = asyncio.create_task(consume_roster())
                    await asyncio.wait_for(settling.wait(), JOB_TEST_TIMEOUT)
                    coordinator.bot_provider = replacement.bot_provider
                await reconcile
        else:
            await consume_roster()
        assert len(conversation.agents.models["code"].requests) == 1
        joined.assert_awaited_once_with()
        if state in {"departed", "invited"}:
            assert (await conversation.job(job_id)).status == "interrupted"
            subscription.assert_not_awaited()
            return
        assert [job.job_id for job in runtime.awaiting_continuation()] == [job_id]
        if state == "cached":
            subscription.assert_awaited_once_with(room_id)
        else:
            subscription.assert_not_awaited()
        bot = coordinator.bot_provider("leader")
        assert bot is not None
        assert bot.client is not None
        if state == "omitted":
            joined.return_value = joined_ids
            await consume_roster()
            subscription.assert_awaited_once_with(room_id)
            assert [job.job_id for job in runtime.awaiting_continuation()] == [job_id]

        bot.first_sync_complete = True
        bot.client.rooms = {room_id: room}
        bot.observed_sliding_join.return_value = True
        monkeypatch.setattr(bot, "has_initial_room_state", AsyncMock(return_value=True))
        monkeypatch.setattr(bot, "is_room_retained", AsyncMock(return_value=True))
        for _ in range(2):
            await coordinator._continue_stopped_jobs(runtime)
            await asyncio.gather(*coordinator._room_retention_probes.values())
        await coordinator._continue_stopped_jobs(runtime)
        await wait_for_status(runtime, job_id, "completed")
        await coordinator._continue_stopped_jobs(runtime)
        assert len(conversation.agents.models["code"].requests) == 2
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_stopped_job_rechecks_its_bot_after_saving_its_continuation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replacing a synced bot during a save does not launch its job or spend a restart attempt."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    conversation.config.matrix_sync = MatrixSyncConfig(mode="sliding")
    await conversation.open(held, answer("Continued under the replacement"))
    room_id = _IDENTITY.room_id
    assert room_id is not None
    try:
        async with _replying(conversation) as reply:
            job_id = await _working_job_of(conversation, reply, started)
        await conversation.restart(continue_jobs=False)
        runtime = conversation.runtime
        context = _delegate_runtime_context(conversation.config, conversation.paths, execution_identity=_IDENTITY)
        coordinator = stopped_job_coordinator(runtime, conversation.config, conversation.paths, context)

        def observe_room() -> None:
            bot = coordinator.bot_provider("leader")
            assert bot is not None
            assert bot.client is not None
            bot.client.rooms = {room_id: nio.MatrixRoom(room_id, "@leader:test")}
            monkeypatch.setattr(bot, "has_initial_room_state", AsyncMock(return_value=True))
            monkeypatch.setattr(bot, "is_room_retained", AsyncMock(return_value=True))

        async def replace_during_save() -> None:
            observe_room()
            replacement = stopped_job_coordinator(runtime, conversation.config, conversation.paths, context)

            def reload_during_save(row: dict, _payload: object) -> None:
                if row["adapter"].get("restart_continuations") == 1:
                    coordinator.bot_provider = replacement.bot_provider

            with monkeypatch.context() as patch:
                intercept_job_saves(patch, before=reload_during_save)
                await coordinator._continue_stopped_jobs(runtime)
                await asyncio.gather(*coordinator._room_retention_probes.values())
                await coordinator._continue_stopped_jobs(runtime)
            assert coordinator.bot_provider is replacement.bot_provider
            assert [job.job_id for job in runtime.awaiting_continuation()] == [job_id]
            assert "restart_continuations" not in (await saved_jobs(tmp_path))[job_id].adapter
            assert len(conversation.agents.models["code"].requests) == 1

        for _ in range(2):
            await replace_during_save()
        observe_room()
        await coordinator._continue_stopped_jobs(runtime)
        await asyncio.gather(*coordinator._room_retention_probes.values())
        await coordinator._continue_stopped_jobs(runtime)
        await wait_for_status(runtime, job_id, "completed")
        assert (await conversation.job(job_id)).adapter["restart_continuations"] == 1
        assert len(conversation.agents.models["code"].requests) == 2
    finally:
        await conversation.close()


@pytest.mark.parametrize("blocked", ["roster", "retention"])
@pytest.mark.asyncio
async def test_a_blocked_sliding_probe_does_not_delay_a_ready_rooms_job(  # noqa: PLR0915 - one three-job restart.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blocked: str,
) -> None:
    """Slow evidence for two jobs in one room must not stall another room under the same bot."""
    first_started, first_held = _held_child()
    second_started, second_held = _held_child()
    ready_started, ready_held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    conversation.config.matrix_sync = MatrixSyncConfig(mode="sliding")
    await conversation.open(first_held, second_held, ready_held, answer("Ready room continued"))
    ready_room = "!ready:example.org"
    ready_owner = replace(_IDENTITY, room_id=ready_room)
    probing, release = asyncio.Event(), asyncio.Event()

    async def blocked_roster() -> frozenset[str]:
        probing.set()
        await release.wait()
        return frozenset({ready_room})

    async def blocked_retention(room_id: str) -> bool:
        if room_id != ready_room:
            probing.set()
            await release.wait()
            return False
        return True

    try:
        for owner, started in ((_IDENTITY, first_started), (_IDENTITY, second_started), (ready_owner, ready_started)):
            record = await conversation.reply(
                _delegate("child", background_after=0),
                answer("Parent free"),
                owner=owner,
            )
            job_id = json.loads(str(answer_of(record, "child").content))["job_id"]
            await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        await conversation.restart(continue_jobs=False)
        runtime = conversation.runtime
        coordinator = stopped_job_coordinator(runtime, conversation.config, conversation.paths, None)
        bot = coordinator.bot_provider("leader")
        assert bot is not None
        assert bot.client is not None
        bot.client.rooms = {ready_room: nio.MatrixRoom(ready_room, "@leader:test")}
        bot.tool_runtime_support.context_for_identity.side_effect = lambda owner: _delegate_runtime_context(
            conversation.config,
            conversation.paths,
            execution_identity=owner,
        )
        roster = AsyncMock(side_effect=blocked_roster if blocked == "roster" else None)
        roster.return_value = frozenset({ready_room, _IDENTITY.room_id})
        retention = AsyncMock(side_effect=blocked_retention if blocked == "retention" else None, return_value=True)
        monkeypatch.setattr(bot, "current_joined_room_ids", roster)
        monkeypatch.setattr(bot, "has_initial_room_state", AsyncMock(return_value=True))
        monkeypatch.setattr(bot, "is_room_retained", retention)
        if blocked == "retention":
            assert _IDENTITY.room_id is not None
            bot.client.rooms[_IDENTITY.room_id] = nio.MatrixRoom(_IDENTITY.room_id, "@leader:test")

        reconcile = asyncio.create_task(coordinator._continue_stopped_jobs(runtime))
        try:
            await asyncio.wait_for(probing.wait(), JOB_TEST_TIMEOUT)
            await asyncio.wait_for(asyncio.shield(reconcile), timeout=2)
            # The ready room's probe is independent of the blocked one, even on the same session.
            await asyncio.gather(
                *(probe for (_, room, _), probe in coordinator._room_retention_probes.items() if room == ready_room),
            )
            await asyncio.wait_for(coordinator._continue_stopped_jobs(runtime), timeout=2)
            await wait_for_status(runtime, job_id, "completed")
            assert [job.owner.room_id for job in runtime.awaiting_continuation()] == [_IDENTITY.room_id] * 2
        finally:
            release.set()
            await reconcile
        if blocked == "retention":
            await asyncio.gather(*coordinator._room_retention_probes.values())
            assert [call.args for call in retention.await_args_list].count((_IDENTITY.room_id,)) == 1
            return
        await asyncio.gather(*coordinator._room_roster_probes.values())
        await coordinator._continue_stopped_jobs(runtime)
        assert not runtime.awaiting_continuation()
        assert sorted(job.status for job in runtime.retained_jobs()) == ["completed", "interrupted", "interrupted"]
        roster.assert_awaited_once_with()
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_one_stopped_job_that_fails_does_not_hold_up_the_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job whose access check raises is retried next pass, and the jobs after it are still continued."""
    _started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, held, answer("First done"), answer("Second done"))
    try:
        record = await conversation.reply(
            calls(
                tool_call("run_subagent", "first", task="Report", agent_name="code", background_after=0),
                tool_call("run_subagent", "second", task="Report", agent_name="code", background_after=0),
            ),
            answer("Parent free"),
        )
        first, second = (json.loads(str(answer_of(record, call).content))["job_id"] for call in ("first", "second"))
        while len(conversation.agents.models["code"].requests) < 2:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        await conversation.runtime.shutdown()
        await conversation._start_runtime()
        await conversation.runtime.recover()
        context = _delegate_runtime_context(conversation.config, conversation.paths, execution_identity=_IDENTITY)
        coordinator = stopped_job_coordinator(conversation.runtime, conversation.config, conversation.paths, context)
        grants = coordinator._grants
        failing, other = (job.job_id for job in conversation.runtime.awaiting_continuation())
        assert {failing, other} == {first, second}

        def failing_grant(job: BackgroundJob, *, stopped: bool) -> tuple[JobGrant, bool | None]:
            if job.job_id == failing:
                msg = "membership store is down"
                raise RuntimeError(msg)
            return grants(job, stopped=stopped)

        monkeypatch.setattr(coordinator, "_grants", failing_grant)
        await coordinator._continue_stopped_jobs(conversation.runtime)
        await wait_for_status(conversation.runtime, other, "completed")
        assert [job.job_id for job in conversation.runtime.awaiting_continuation()] == [failing]
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_job_whose_replys_record_cannot_be_read_ends_as_stopped_and_the_others_recover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply record that cannot be read ends its job as a stopped reply's, and recovery goes on to the other jobs."""
    _started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, held, answer("Never"))
    try:
        record = await conversation.reply(
            calls(
                tool_call("run_subagent", "first", task="Report", agent_name="code", background_after=0),
                tool_call("run_subagent", "second", task="Report", agent_name="code", background_after=0),
            ),
            answer("Parent free"),
        )
        first, second = (json.loads(str(answer_of(record, call).content))["job_id"] for call in ("first", "second"))
        while len(conversation.agents.models["code"].requests) < 2:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        await conversation.runtime.shutdown()

        async def unreadable(job: BackgroundJob) -> bool:
            if job.job_id == first:
                msg = "journal is down"
                raise RuntimeError(msg)
            return False

        monkeypatch.setattr(conversation, "_reply_stopped", unreadable)
        await conversation._start_runtime()
        with capture_logs() as logs:
            await conversation.runtime.recover()
        job = await conversation.job(first)
        assert (job.status, job.result) == ("interrupted", _REPLY_STOPPED_REASON)
        assert [job.job_id for job in conversation.runtime.awaiting_continuation()] == [second]
        assert [log["job_id"] for log in logs if log["log_level"] == "warning"] == [first]
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_continuation_that_fails_to_start_ends_its_job_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure while preparing a continuation ends that job as before and leaves the worker's pass running."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, answer("Never"))

    async def fail(*_args: object, **_kwargs: object) -> None:
        msg = "broken handle"
        raise RuntimeError(msg)

    try:
        record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
        job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        monkeypatch.setattr(tool_job_coordinator, "continued_subagent_job", fail)
        await conversation.restart()
        job = await conversation.job(job_id)
        assert (job.status, job.result) == ("interrupted", RESTART_INTERRUPTION_REASON)
    finally:
        await conversation.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["restart", "crash"])
async def test_a_stopped_subagent_cancelled_before_it_continues_ends_cancelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """Losing access, or a cancel, before the continuation starts ends the job cancelled, and its child never runs."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, answer("Never"))
    try:
        record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
        job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        conversation.allowed = False
        await _stop(conversation, stop)
        assert conversation.runtime._entries[job_id].job.status == "running"
        await conversation.runtime.cancel_revoked()
        await wait_for_status(conversation.runtime, job_id, "cancelled")
        conversation.allowed = True
        await conversation.continue_stopped()
        assert (await conversation.job(job_id)).status == "cancelled"
        assert len(conversation.agents.models["code"].requests) == 1
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_losing_access_while_the_parent_waits_fails_its_call_not_its_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Revoked access ends the parent's wait with a failed call; the reply itself completes."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held)
    try:
        replying = asyncio.create_task(conversation.reply(_delegate("waiting"), answer("Parent done")))
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        conversation.allowed = False
        await conversation.runtime.cancel_revoked()
        record = await replying
        assert record.status is RunStatus.completed
        answered = answer_of(record, "waiting")
        assert (answered.content, answered.tool_call_error) == ("Tool job is not available in this conversation.", True)
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_a_subagent_call_an_approval_rule_gates_pauses_the_reply_for_its_own_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reply pauses on a card for the call itself, before any job or child starts."""
    conversation = _Conversation(tmp_path, monkeypatch)
    conversation.config.tool_approval.rules.append(ApprovalRuleConfig(match="run_subagent", action="require_approval"))
    await conversation.open(answer("Never"))
    try:
        record = await conversation.reply(_delegate("gated"), answer("Never"))
        assert record.status is RunStatus.paused
        [asked] = [requirement.tool_execution for requirement in record.requirements]
        assert (asked.tool_name, asked.tool_args, asked.requires_confirmation, asked.approval_type) == (
            "run_subagent",
            {"task": "Report", "agent_name": "code"},
            True,
            POLICY_CONFIRMATION_APPROVAL_TYPE,
        )
        assert conversation.runtime.retained_jobs() == ()
        assert conversation.agents.models["code"].requests == []
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("crash", [False, True], ids=["restart", "crash"])
async def test_a_job_stopped_before_its_child_started_ends_interrupted_without_running_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    crash: bool,
) -> None:
    """A subagent job a restart or crash stops before it starts its child never runs it; it reports the interruption."""
    held = asyncio.Event()

    async def hold_before(**_kwargs: object) -> object:
        held.set()
        await asyncio.Event().wait()
        raise AssertionError

    monkeypatch.setattr(delegation_execution, "before_delegation", hold_before)
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(answer("Never"))
    try:
        record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
        job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
        await asyncio.wait_for(held.wait(), JOB_TEST_TIMEOUT)
        await conversation.restart(crash=crash)
        job = await conversation.job(job_id)
        assert (job.status, job.result) == ("interrupted", RESTART_INTERRUPTION_REASON)
        assert conversation.agents.models["code"].requests == []
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_subagent_calls_of_one_step_run_together(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two subagent calls in one model step run as two jobs at once, as any managed calls do."""
    both = asyncio.Barrier(2)

    async def meet() -> None:
        await asyncio.wait_for(both.wait(), JOB_TEST_TIMEOUT)

    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open([Await(meet), *answer("One")], [Await(meet), *answer("Two")])
    try:
        record = await conversation.reply(
            calls(
                tool_call("run_subagent", "first", task="Report", agent_name="code"),
                tool_call("run_subagent", "second", task="Review", agent_name="code"),
            ),
            answer("Both done"),
        )
        assert {json.loads(str(answer_of(record, call_id).content))["result"] for call_id in ("first", "second")} == {
            "One",
            "Two",
        }
        assert sorted(job.status for job in conversation.runtime.retained_jobs()) == ["completed", "completed"]
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_two_follow_ups_to_one_subagent_in_one_step_run_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Of two follow-ups to one subagent in one step, the one whose job finds the other's turn running fails as busy."""
    both_resolved, release, started = asyncio.Barrier(2), asyncio.Event(), asyncio.Event()
    second_waiting = asyncio.Event()
    resolve = lookup_follow_up_target
    reserve = reserve_child_turn

    async def resolve_together(
        arguments: Mapping[str, object],
        *,
        owner: ToolExecutionIdentity,
        config: Config,
        runtime_paths: RuntimePaths,
        depth: int,
    ) -> _FollowUpLookup:
        lookup = await resolve(arguments, owner=owner, config=config, runtime_paths=runtime_paths, depth=depth)
        if lookup.target is not None:
            # A job registered before the other lookup would make that lookup return busy before reservation.
            async with asyncio.timeout(5):
                await both_resolved.wait()
        return lookup

    async def reserve_new(child: DelegationChild, *, owner: ToolExecutionIdentity, runtime_paths: RuntimePaths) -> None:
        if child.task == "Second continuation":
            second_waiting.set()
            await started.wait()
        try:
            await reserve(child, owner=owner, runtime_paths=runtime_paths)
        except SubagentSessionError:
            release.set()
            raise

    async def hold_nested() -> None:
        started.set()
        await release.wait()

    def peer_agents(agent: str) -> list[str]:
        request = conversation.agents.models[agent].requests[-1]
        result = next(message for message in request.messages if message.tool_call_id == "list")
        return [peer["agent"] for peer in json.loads(str(result.content))["peers"]]

    conversation = _Conversation(tmp_path, monkeypatch, _swarm_config())
    await conversation.open(
        answer("First answer"),
        [Await(second_waiting.wait), *calls(tool_call("list_peers", "list"))],
        calls(_spawn("research")),
        answer("Follow-up answer"),
    )
    _script(
        conversation,
        research=ScriptedModel(
            [
                calls(tool_call("list_peers", "list")),
                [Await(hold_nested), *answer("Kept running")],
            ],
        ),
    )
    try:
        reply = await conversation.reply(_delegate("first"), answer("Done"))
        subagent_id = subagent_id_from_result(answer_of(reply, "first").content)
        monkeypatch.setattr(delegate_tools, "lookup_follow_up_target", resolve_together)
        monkeypatch.setattr(delegation_execution, "reserve_child_turn", reserve_new)
        record = await conversation.reply(
            calls(
                tool_call("continue_subagent", "again", subagent_id=subagent_id, message="First continuation"),
                tool_call("continue_subagent", "twice", subagent_id=subagent_id, message="Second continuation"),
            ),
            answer("Done"),
        )
        answers = [json.loads(str(answer_of(record, call_id).content))["result"] for call_id in ("again", "twice")]
        assert answers.count("Follow-up answer") == 1
        assert sum(answer.startswith(f"Delegation to 'code' failed: {SUBAGENT_BUSY}") for answer in answers) == 1
        assert len(conversation.agents.models["code"].requests) == 4
        assert _child_job(conversation, "research").status == "completed"
        assert peer_agents("code") == []
        assert peer_agents("research") == ["code"]
        assert "Kept running" in _request_text(conversation, "code")
    finally:
        release.set()
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_a_copied_subagent_call_never_starts_a_second_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call dispatched again under the same run and call ID meets its job and is refused; its child ran once."""
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(answer("Only answer"), answer("Never"))
    try:
        record = await conversation.reply(_delegate("same"), _delegate("same"), answer("Done"))
        answered = [str(message.content) for message in record.messages or () if message.tool_call_id == "same"]
        assert json.loads(answered[0])["result"] == "Only answer"
        assert answered[1] == "Tool job is not available in this conversation."
        assert len(conversation.agents.models["code"].requests) == 1
        assert len(conversation.runtime.retained_jobs()) == 1
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_a_running_subagent_job_saves_the_child_it_started_with_its_audit_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once its child started, the saved job names the child's audit record, so recovery after a crash can finish it."""
    started, held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held)
    try:
        record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
        job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        saved = delegation_child((await saved_jobs(tmp_path))[job_id])
        assert saved.status == "running"
        assert saved.record_locator is not None
        assert saved.record_locator["delegation_id"] == saved.delegation_id
    finally:
        await conversation.close()


def _swarm_config() -> Config:
    config = _config()
    config.agents["code"].delegate_to = ["research", "review"]
    config.agents["research"] = AgentConfig(display_name="Research", delegate_to=["reader"])
    config.agents["review"] = AgentConfig(display_name="Review", tools=["report"])
    config.agents["reader"] = AgentConfig(display_name="Reader")
    for name in ("research", "review", "reader"):
        with_responder_access(config, name, users=[DELEGATING_REQUESTER])
    return config


def _script(conversation: _Conversation, **models: ScriptedModel) -> None:
    conversation.agents.models = {**conversation.agents.models, **models}


def _spawn(agent: str, *, background_after: float | None = None) -> dict:
    return tool_call("run_subagent", agent, task=f"Ask {agent}", agent_name=agent, background_after=background_after)


def _request_text(conversation: _Conversation, agent: str, index: int = -1) -> str:
    return "\n".join(str(message.content) for message in conversation.agents.models[agent].requests[index].messages)


def _runtime_text(conversation: _Conversation, agent: str) -> str:
    """The notices and notes in the last request, which must not count as the requester's words."""
    messages = conversation.agents.models[agent].requests[-1].messages
    return "\n".join(str(message.content) for message in messages if is_parent_steering_message(message))


@pytest.mark.asyncio
async def test_subagent_jobs_overlap_and_only_their_starter_sees_their_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run peers concurrently and hand every result only to the agent that requested it."""
    both = asyncio.Barrier(2)
    conversation = _Conversation(tmp_path, monkeypatch, _swarm_config())
    await conversation.open(calls(_spawn("research"), _spawn("review")), answer("Code report"))
    _script(
        conversation,
        research=ScriptedModel([[Await(both.wait), *calls(_spawn("reader"))], answer("Research report")]),
        review=ScriptedModel([[Await(both.wait), *answer("Review report")]]),
        reader=ScriptedModel([answer("Reader report")]),
    )
    try:
        record = await conversation.reply(_delegate("lead"), answer("Chat report"))
        assert json.loads(str(answer_of(record, "lead").content))["result"] == "Code report"
        assert "Research report" in _request_text(conversation, "code")
        assert "Review report" in _request_text(conversation, "code")
        assert "Reader report" in _request_text(conversation, "research")
        reader_request = conversation.agents.models["reader"].requests[0]
        assert "job" not in {tool.name for tool in reader_request.tools}
        assert "Your subagents run only" not in _request_text(conversation, "reader")
        assert "Reader report" not in _request_text(conversation, "code")
        assert not any(
            f"{name} report" in _request_text(conversation, "leader") for name in ("Research", "Review", "Reader")
        )
        assert sorted(
            (job.depth, job.owner.agent_name, job.status) for job in conversation.runtime.retained_jobs()
        ) == [
            (0, "leader", "completed"),
            (1, "code", "completed"),
            (1, "code", "completed"),
            (2, "research", "completed"),
        ]
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_cancelling_a_lead_races_a_child_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A journal write in flight cannot leave a child behind when its lead ends."""
    saving, saved = asyncio.Event(), asyncio.Event()

    async def hold(row: dict, _payload: object) -> None:
        if row["depth"] == 1 and not saving.is_set():
            saving.set()
            await saved.wait()

    conversation = _Conversation(tmp_path, monkeypatch, _swarm_config())
    await conversation.open(calls(_spawn("research", background_after=0)), answer("Never"))
    _script(conversation, research=ScriptedModel([_held_child()[1]]))
    try:
        intercept_job_saves(monkeypatch, before=hold)
        record = await conversation.reply(_delegate("lead", background_after=0), answer("Chat report"))
        job_id = json.loads(str(answer_of(record, "lead").content))["job_id"]
        async with asyncio.timeout(JOB_TEST_TIMEOUT):
            await saving.wait()
            cancelling = asyncio.create_task(conversation.runtime.cancel(job_id, owner=_IDENTITY, depth=0, drain=True))
            saved.set()
            assert (await cancelling).status == "cancelled"
        jobs = conversation.runtime.retained_jobs()
        assert sorted((job.depth, job.status) for job in jobs) == [(0, "cancelled"), (1, "cancelled")]
        assert all(
            entry.claim is None and (entry.task is None or entry.task.done())
            for entry in conversation.runtime._entries.values()
        )
    finally:
        saved.set()
        await conversation.close()


def _child_job(conversation: _Conversation, name: str) -> BackgroundJob:
    [job] = [job for job in conversation.runtime.retained_jobs() if job.tool_name == name]
    return job


def _job_action(conversation: _Conversation, name: str, action: str = "wait", **options: object) -> list:
    call = tool_call("job", action)

    async def resolve() -> None:
        call["function"]["arguments"] = json.dumps(
            {"action": action, "job_id": _child_job(conversation, name).job_id, **options},
        )

    return [Await(resolve), *calls(call)]


async def _wait_until_awaited(conversation: _Conversation, name: str, *, requests: int = 2) -> None:
    async with asyncio.timeout(JOB_TEST_TIMEOUT):
        while not (  # noqa: ASYNC110 - Claim acquisition has no event.
            len(conversation.agents.models["code"].requests) >= requests
            and any(
                job.tool_name == name and job.job_id in conversation.runtime.awaited_job_ids()
                for job in conversation.runtime.retained_jobs()
            )
        ):
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["ending", "blocker", "steer", "peer"])
async def test_a_nested_wait_wakes_only_its_lead(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
) -> None:
    """Another child or a steer wakes the lead even though its chosen child is still running."""
    wake, noticed, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
    conversation = _Conversation(tmp_path, monkeypatch, _swarm_config())

    async def observe() -> None:
        noticed.set()
        await finish.wait()

    await conversation.open(
        calls(_spawn("research", background_after=0), _spawn("review", background_after=0)),
        _job_action(conversation, "research"),
        [Await(observe), *calls(tool_call("job", "owned", action="list"))],
        answer("Provisional"),
        answer("Final"),
    )
    if reason == "blocker":
        review = [
            [Await(wake.wait), *calls(tool_call("notify_parent", "block", kind="blocker", message="Review blocked"))],
            _held_child()[1],
        ]
    elif reason == "peer":
        send = tool_call("send_peer_message", "peer")

        async def address_lead() -> None:
            await wake.wait()
            child = delegation_child(_child_job(conversation, "code"))
            send["function"]["arguments"] = json.dumps({"to": child.subagent_id, "text": "Peer plan"})

        review = [[Await(address_lead), *calls(send)], _held_child()[1]]
    else:
        review = [[Await(wake.wait), *answer("Review ended")]]
    _script(conversation, research=ScriptedModel([_held_child()[1]]), review=ScriptedModel(review))
    try:
        record = await conversation.reply(_delegate("lead", background_after=0), answer("Chat report"))
        subagent_id = json.loads(str(answer_of(record, "lead").content))["subagent_id"]
        await _wait_until_awaited(conversation, "research")
        if reason == "steer":
            steered = await conversation.reply(
                calls(tool_call("steer_subagent", "steer", subagent_id=subagent_id, message="Change plan")),
                answer("Steered"),
            )
            assert '"status": "queued"' in str(answer_of(steered, "steer").content)
        else:
            wake.set()
        await asyncio.wait_for(noticed.wait(), JOB_TEST_TIMEOUT)
        text = _request_text(conversation, "code")
        review_job = _child_job(conversation, "review")
        expected = {
            "ending": delegation_child(review_job).subagent_id,
            "blocker": "Review blocked",
            "steer": "Change plan",
            "peer": "Peer plan",
        }[reason]
        assert expected in text
        if reason in {"steer", "peer"}:
            assert '"wake_reason": "released"' in text
        key = ConversationKey("leader", _IDENTITY.room_id, None, DELEGATING_REQUESTER, False)
        assert not await conversation.runtime.active_blocker_jobs(key)
        assert not await conversation.runtime.ended_jobs(key)
        assert not conversation.runtime.blocker_follow_up_candidate_keys()
        assert _jobs_state_content(conversation.runtime.live_jobs())["total"] == 1
        assert [
            job.tool_name for job in conversation_jobs(conversation.runtime, room_id=key.room_id, thread_id=None)
        ] == ["code"]
        finish.set()
        await wait_for_status(conversation.runtime, _child_job(conversation, "code").job_id, "completed")
        assert expected not in _request_text(conversation, "leader")
        assert '"tool": "research"' in _request_text(conversation, "code")
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_answering_a_lead_warns_once_and_settles_read_unread_and_cancelled_spend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lead's first answer is nudged; its second ends the remaining work and charges each result once."""
    config = _swarm_config()
    config.agents["code"].delegate_to.append("reader")
    config.models["default"] = ModelConfig(provider="openai", id="priced", pricing=ModelPricing(input=1, output=1))
    conversation = _Conversation(tmp_path, monkeypatch, config)
    held, refuse = asyncio.Event(), asyncio.Event()

    async def stop_here() -> None:
        held.set()
        await asyncio.Event().wait()

    async def children_ready() -> None:
        await held.wait()
        await wait_for_status(conversation.runtime, _child_job(conversation, "review").job_id, "completed")
        refuse.set()
        [refused] = [
            job for job in conversation.runtime.retained_jobs() if job.tool_name == "reader" and not job.consumed
        ]
        await wait_for_status(conversation.runtime, refused.job_id, "failed")

    async def veto(**kwargs: Any) -> _DelegationHookState:  # noqa: ANN401 - Match the hook's keyword arguments.
        state = await hooks_before_delegation(**kwargs)
        if kwargs["arguments"].get("task") == "Refuse this":
            await refuse.wait()
            state.blocked_result = "Refused"
        return state

    monkeypatch.setattr(delegation_execution, "before_delegation", veto)
    await conversation.open(
        calls(
            _spawn("reader"),
            _spawn("research", background_after=0),
            _spawn("review", background_after=0),
            tool_call("run_subagent", "refused", task="Refuse this", agent_name="reader", background_after=0),
        ),
        [Await(children_ready), *answer("Provisional")],
        answer("Final"),
        answer("Follow-up"),
    )
    _script(
        conversation,
        reader=ScriptedModel([answer("Read", usage(100_000, 0))]),
        review=ScriptedModel([answer("Unread", usage(200_000, 0))]),
        research=ScriptedModel(
            [
                calls(tool_call("notify_parent", "working", message="Working"), metrics=usage(300_000, 0)),
                [Await(stop_here)],
            ],
        ),
    )
    for model in conversation.agents.models.values():
        assert isinstance(model, ScriptedModel)
        model.identity = model_identity(config.models["default"])
    try:
        record = await conversation.reply(_delegate("lead"), answer("Done"))
        assert json.loads(str(answer_of(record, "lead").content))["result"] == "Final"
        assert "Subagents still running: 1. Unread results: 2." in _runtime_text(conversation, "code")
        assert len(conversation.agents.models["code"].requests) == 3
        assert _child_job(conversation, "research").status == "cancelled"
        lead = delegation_child(_child_job(conversation, "code"))
        assert lead.subagents_cost_usd == pytest.approx(0.6)
        assert not lead.subagents_cost_unknown
        follow_up = await conversation.reply(
            calls(tool_call("continue_subagent", "again", subagent_id=lead.subagent_id, message="One more thing")),
            answer("Done again"),
        )
        assert json.loads(str(answer_of(follow_up, "again").content))["result"] == "Follow-up"
    finally:
        await conversation.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["approved", "denied", "cancelled"])
async def test_approving_work_inside_a_swarm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decision: str,
) -> None:
    """A nested job asks privately while the lead goes on, or a paused lead is cancelled with its own child."""
    resumed = asyncio.Event()
    config = _swarm_config()
    config.models["default"] = ModelConfig(provider="openai", id="priced", pricing=ModelPricing(input=1, output=1))
    conversation = _Conversation(tmp_path, monkeypatch, config)
    gating = calls(tool_call("write_report", "write-once"))
    with registered_report_tool() as reports:
        await conversation.open(
            calls(
                _spawn("research", background_after=0)
                if decision == "cancelled"
                else _spawn("review", background_after=0),
            ),
            gating
            if decision == "cancelled"
            else [Await(resumed.wait), *calls(tool_call("job", "collect", action="collect"))],
            answer("Lead done"),
        )
        child_started, child_held = _held_child()
        _script(
            conversation,
            research=ScriptedModel(
                [calls(tool_call("notify_parent", "spent", message="Working"), metrics=usage(100_000, 0)), child_held],
                identity=model_identity(config.models["default"]),
            ),
            review=ScriptedModel([gating, answer("Review done")]),
        )
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), conversation.runtime.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        try:
            await conversation.reply(_delegate("lead", background_after=0), answer("Chat free"))
            await asyncio.wait_for(cards.posted.wait(), JOB_TEST_TIMEOUT)
            lead_job = _child_job(conversation, "code")
            if decision == "cancelled":
                await asyncio.wait_for(child_started.wait(), JOB_TEST_TIMEOUT)
                assert lead_job.status == "awaiting_approval"
                assert _child_job(conversation, "research").status == "running"
                await conversation.runtime.cancel(lead_job.job_id, owner=_IDENTITY, depth=0, drain=True)
                assert _child_job(conversation, "research").status == "cancelled"
                assert delegation_child(_child_job(conversation, "code")).subagents_cost_usd == pytest.approx(0.1)
            else:
                nested = _child_job(conversation, "review")
                assert (lead_job.status, nested.status) == ("running", "awaiting_approval")
                key = ConversationKey("leader", _IDENTITY.room_id, None, DELEGATING_REQUESTER, False)
                assert (await conversation.runtime.conversation_working_state(key)).awaiting_approval
                assert [run_id for run_id, _call_id, _tool in cards.requested] == [tool_job_run_id(nested.job_id)]
                cards.decision.set_result(BackgroundApprovalDecision(decision, "Decided"))
                await wait_for_status(conversation.runtime, nested.job_id, "completed")
                resumed.set()
                await wait_for_status(conversation.runtime, lead_job.job_id, "completed")
                assert "Review done" in _request_text(conversation, "code")
            assert reports.written == (["written"] if decision == "approved" else [])
        finally:
            if not cards.decision.done():
                cards.decision.cancel()
            await conversation.close()


@pytest.mark.asyncio
async def test_cancelling_a_lead_drains_revoked_descendants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn teardown does not need permission to read a descendant's job or result."""
    config = _swarm_config()
    with_responder_access(config, "leader", users=[DELEGATING_REQUESTER])
    conversation = _Conversation(tmp_path, monkeypatch, config)
    coordinator = None

    def grant(job: BackgroundJob) -> JobGrant:
        assert coordinator is not None
        return coordinator._grant(job)

    conversation.grant = grant
    deepest, held = _held_child()
    await conversation.open(calls(_spawn("research")), answer("Never"))
    coordinator = stopped_job_coordinator(conversation.runtime, config, conversation.paths, None)
    _script(
        conversation,
        research=ScriptedModel([calls(_spawn("reader")), answer("Never")]),
        reader=ScriptedModel([held]),
    )
    try:
        await conversation.reply(_delegate("lead", background_after=0), answer("Chat free"))
        await asyncio.wait_for(deepest.wait(), JOB_TEST_TIMEOUT)
        config.agents["code"].delegate_to = []
        config.agents["research"].delegate_to = []
        job = _child_job(conversation, "code")
        assert (
            await conversation.runtime.cancel(job.job_id, owner=_IDENTITY, depth=0, drain=True)
        ).status == "cancelled"
        assert {(job.depth, job.status) for job in conversation.runtime.retained_jobs()} == {
            (0, "cancelled"),
            (1, "cancelled"),
            (2, "cancelled"),
        }
        assert not conversation.runtime.awaited_job_ids()
        assert all(entry.task is None and entry.drain is None for entry in conversation.runtime._entries.values())
    finally:
        await conversation.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("during_admission", [False, True])
async def test_a_stopped_reply_refuses_a_late_nested_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    during_admission: bool,
) -> None:
    """A Stop travels down to a job published after the reply's Stop enumerated the runtime."""
    can_start, saving, saved = asyncio.Event(), asyncio.Event(), asyncio.Event()
    conversation = _Conversation(tmp_path, monkeypatch, _swarm_config())

    async def hold(row: dict, _payload: object) -> None:
        if during_admission and row["depth"] == 1 and not saving.is_set():
            saving.set()
            await saved.wait()

    async def child_ended() -> None:
        await wait_for_status(conversation.runtime, _child_job(conversation, "review").job_id, "cancelled")

    with registered_report_tool() as reports:
        await conversation.open(
            [Await(can_start.wait), *calls(_spawn("review", background_after=0))],
            [Await(child_ended), *calls(tool_call("job", "collect", action="collect"))],
            answer("Lead done"),
        )
        _script(conversation, review=ScriptedModel([calls(tool_call("write_report", "write")), answer("Never")]))
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), conversation.runtime.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        intercept_job_saves(monkeypatch, before=hold)
        try:
            async with _replying(conversation) as reply, asyncio.timeout(JOB_TEST_TIMEOUT):
                await conversation.reply(_delegate("lead", background_after=0), answer("Chat free"))
                lead_id = _child_job(conversation, "code").job_id
                if during_admission:
                    can_start.set()
                    await saving.wait()
                    stopping = asyncio.create_task(reply.stop())
                    try:
                        while not conversation.runtime._entries[lead_id].control.reply_stopped:  # noqa: ASYNC110
                            await asyncio.sleep(0)
                    finally:
                        saved.set()
                    await stopping
                else:
                    await reply.stop()
                    can_start.set()
                await wait_for_status(conversation.runtime, lead_id, "completed")
                nested = _child_job(conversation, "review")
                assert (nested.reply_id, nested.reply_stop_order) == (reply.span.reply_id, None)
                assert nested.status == "cancelled"
                assert not cards.posted.is_set()
                assert reports.written == []
        finally:
            cards.decision.cancel()
            await conversation.close()


@pytest.mark.asyncio
@_STOPS
async def test_restart_only_resumes_the_root_job_and_carries_unread_spend(  # noqa: PLR0915 - Two turns and three job levels.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """A resumed lead can continue an interrupted child and cannot spend its earlier cap again."""
    config = _swarm_config()
    config.models["default"] = ModelConfig(provider="openai", id="priced", pricing=ModelPricing(input=1, output=1))
    identity = model_identity(config.models["default"])
    lead_started, lead_held = _held_child()
    child_started, child_held = _held_child()
    deepest_started, deepest_held = _held_child()
    conversation = _Conversation(tmp_path, monkeypatch, config)
    follow = tool_call("continue_subagent", "follow")
    followed_id = None

    async def resolve() -> None:
        assert followed_id is not None
        follow["function"]["arguments"] = json.dumps({"subagent_id": followed_id, "message": "Please finish"})

    await conversation.open(
        calls(_spawn("review")),
        answer("Prior turn"),
        calls(_spawn("research", background_after=0), metrics=usage(50_000, 0)),
        lead_held,
        [Await(resolve), *calls(follow)],
        calls(tool_call("job", "collect", action="collect")),
        answer("Lead resumed"),
    )
    code = conversation.agents.models["code"]
    assert isinstance(code, ScriptedModel)
    code.identity = identity
    _script(
        conversation,
        review=ScriptedModel([answer("Prior cost", usage(400_000, 0))], identity=identity),
        research=ScriptedModel(
            [
                calls(_spawn("reader", background_after=0), metrics=usage(100_000, 0)),
                child_held,
                calls(tool_call("job", "collect", action="collect")),
                answer("Resumed research", usage(20_000, 0)),
            ],
            identity=identity,
        ),
        reader=ScriptedModel(
            [
                calls(tool_call("notify_parent", "checkpoint", message="Before restart"), metrics=usage(200_000, 0)),
                deepest_held,
            ],
            identity=identity,
        ),
    )
    try:
        first = await conversation.reply(_delegate("first"), answer("Prior chat"))
        code_id = subagent_id_from_result(answer_of(first, "first").content)
        again = calls(
            tool_call(
                "continue_subagent",
                "again",
                subagent_id=code_id,
                message="New turn",
                max_cost_usd=1,
                background_after=0,
            ),
        )
        second = await conversation.reply(again, answer("Chat free"))
        lead_id = json.loads(str(answer_of(second, "again").content))["job_id"]
        async with asyncio.timeout(JOB_TEST_TIMEOUT):
            await asyncio.gather(lead_started.wait(), child_started.wait(), deepest_started.wait())
            research = _child_job(conversation, "research")
            followed_id = delegation_child(research).subagent_id
            await _stop(conversation, stop)
            entry = conversation.runtime._entries[lead_id]
            while not entry.job.is_terminal:
                await entry.changed.wait()
            assert entry.job.status == "completed", (entry.job.status, entry.job.result)
        lead = delegation_child(await conversation.job(lead_id))
        assert lead.max_cost_usd == pytest.approx(0.65)
        assert lead.cost_usd == pytest.approx(0.37)
        assert "Resumed research" in _request_text(conversation, "code")
        assert followed_id in _request_text(conversation, "code", -3)
        assert "interrupted" in _request_text(conversation, "code", -3)
        interrupted = conversation.runtime.retained_job(research.job_id)
        assert interrupted is not None
        assert interrupted.status == "interrupted"
        [completed] = [
            job
            for job in conversation.runtime.retained_jobs()
            if job.tool_name == "research" and job.job_id != research.job_id
        ]
        assert completed.status == "completed", completed.result
        assert delegation_child(completed).session_id == delegation_child(interrupted).session_id
        prior_run = await read_child_run(delegation_child(interrupted), conversation.config, conversation.paths)
        assert prior_run is not None
        assert any(tool.tool_name == "run_subagent" for tool in prior_run.tools or ())
        assert _child_job(conversation, "reader").status == "interrupted"
        assert len(conversation.agents.models["reader"].requests) == 2
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_paused_lead_keeps_counting_running_children_against_its_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the resumed lead's combined spend reaches the limit, without another tool request or nudge."""
    config = _swarm_config()
    config.models["default"] = ModelConfig(provider="openai", id="priced", pricing=ModelPricing(input=1, output=1))
    conversation = _Conversation(tmp_path, monkeypatch, config)
    child_spend = asyncio.Event()
    spent, held = _held_child()
    with registered_report_tool() as reports:
        await conversation.open(
            calls(_spawn("research", background_after=0), metrics=usage(100_000, 0)),
            calls(tool_call("write_report", "approve"), metrics=usage(100_000, 0)),
            calls(tool_call("job", "list", action="list"), metrics=usage(450_000, 0)),
            answer("Partial report"),
        )
        _script(
            conversation,
            research=ScriptedModel(
                [
                    [
                        Await(child_spend.wait),
                        *calls(tool_call("notify_parent", "spend", message="Working"), metrics=usage(400_000, 0)),
                    ],
                    held,
                ],
            ),
        )
        for model in conversation.agents.models.values():
            assert isinstance(model, ScriptedModel)
            model.identity = model_identity(config.models["default"])
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), conversation.runtime.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        try:
            await conversation.reply(_delegate("lead", background_after=0, max_cost_usd=1), answer("Chat free"))
            async with asyncio.timeout(JOB_TEST_TIMEOUT):
                await cards.posted.wait()
                job = _child_job(conversation, "code")
                assert job.status == "awaiting_approval"
                child_spend.set()
                await spent.wait()
                cards.decision.set_result(BackgroundApprovalDecision("approved", "Go ahead"))
                entry = conversation.runtime._entries[job.job_id]
                while not entry.job.is_terminal:
                    await entry.changed.wait()
            lead = delegation_child(entry.job)
            assert lead.budget_stopped, entry.job.result
            assert lead.cost_usd == pytest.approx(1.05)
            assert _child_job(conversation, "research").status == "cancelled"
            assert len(conversation.agents.models["code"].requests) == 3
            assert "Unread results:" not in _request_text(conversation, "code")
            assert reports.written == ["written"]
        finally:
            if not cards.decision.done():
                cards.decision.cancel()
            await conversation.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["wait", "cancel", "plugin"])
async def test_an_authored_lead_can_manage_a_child_it_backgrounded(  # noqa: C901, PLR0915 - Three ways to end the same lead turn.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    """An authored lead can read a child or answer without a reminder after cancellation or a plugin stop."""
    config = _swarm_config()
    config.agents["code"].delegate_to.append("code")
    conversation = _Conversation(tmp_path, monkeypatch, config)
    started, release, unwinding = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def work() -> None:
        started.set()
        try:
            await release.wait()
        finally:
            unwinding.set()
            if ending == "cancel":
                await release.wait()

    async def finish_work() -> None:
        release.set()

    async def still_cancelling() -> None:
        await unwinding.wait()
        assert _child_job(conversation, "review").status == "cancel_requested"

    @hook("turn:after_answer", agents=["code"])
    async def stop(ctx: AfterAnswerContext) -> None:
        if ctx.answer == "Copy finished":
            assert _child_job(conversation, "review").status == "running"
            ctx.stop()

    steps = {
        "wait": [
            [Await(started.wait), *_job_action(conversation, "review", wait_timeout=0)],
            [Await(finish_work), *_job_action(conversation, "review")],
            answer("Copy finished"),
        ],
        "cancel": [
            [Await(started.wait), *_job_action(conversation, "review", "cancel")],
            [Await(still_cancelling), *answer("Copy finished")],
        ],
        "plugin": [[Await(started.wait), *answer("Copy finished")]],
    }[ending]
    await conversation.open(
        calls(
            tool_call(
                "run_subagent",
                "copy",
                task="Coordinate",
                agent_name="code",
                system_prompt="You lead.",
                tools=["delegate"],
            ),
        ),
        calls(_spawn("review", background_after=0)),
        *steps,
        answer("Code finished"),
    )
    _script(conversation, review=ScriptedModel([[Await(work), *answer("Review delivered")]]))
    drain = conversation.runtime.cancel_and_drain_owned

    async def release_and_drain(*, owner: ToolExecutionIdentity, depth: int = 0) -> tuple[BackgroundJob, ...]:
        release.set()
        return await drain(owner=owner, depth=depth)

    if ending == "cancel":
        monkeypatch.setattr(conversation.runtime, "cancel_and_drain_owned", release_and_drain)
    if ending == "plugin":
        publish_hook_plugin(config, conversation.paths, "stop", [stop])
    try:
        record = await conversation.reply(_delegate("lead"), answer("Done"))
        assert json.loads(str(answer_of(record, "lead").content))["result"] == "Code finished"
        requests = conversation.agents.models["code"].requests
        assert {tool.name for tool in requests[1].tools} >= {"job", "run_subagent", "steer_subagent"}
        assert len(requests) == len(steps) + 3
        assert all("Unread results:" not in _request_text(conversation, "code", i) for i in range(len(requests)))
        assert _child_job(conversation, "review").status == ("completed" if ending == "wait" else "cancelled")
        assert "Copy finished" in _request_text(conversation, "code")
        if ending == "wait":
            for request in requests[2:4]:
                receipt = next(message for message in reversed(request.messages) if message.role == "tool")
                handle = json.loads(str(receipt.content))
                assert "wake_reason" not in handle
                assert f'call job(action="wait", job_id="{handle["job_id"]}")' in handle["note"]
                assert "If you finish your answer now, this job will be stopped." in handle["note"]
            assert "Review delivered" in _request_text(conversation, "code", 4)
    finally:
        release.set()
        await conversation.close()


@pytest.mark.asyncio
async def test_nested_jobs_distinguish_reused_call_ids_across_approval_resumes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two approval pauses in one lead run execute each approved nested call only once."""
    config = _swarm_config()
    config.tool_approval.rules.append(
        ApprovalRuleConfig(
            match="run_subagent",
            agents="code",
            arguments={"agent_name": "review"},
            action="require_approval",
        ),
    )
    conversation = _Conversation(tmp_path, monkeypatch, config)
    await conversation.open(
        calls(_spawn("review"), _spawn("research")),
        calls(tool_call("run_subagent", "again", task="Ask again", agent_name="review")),
        calls(tool_call("run_subagent", "again", task="Reuse ID without approval", agent_name="research")),
        answer("Code finished"),
    )
    _script(
        conversation,
        review=ScriptedModel([answer("First review"), answer("Second review")]),
        research=ScriptedModel([answer("First research"), answer("Second research")]),
    )
    cards = JobApprovalCards(asyncio.get_running_loop().create_future(), conversation.runtime.journal)
    cards.decision.set_result(BackgroundApprovalDecision("approved", None))
    monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
    try:
        record = await conversation.reply(_delegate("lead"), answer("Done"))
        assert json.loads(str(answer_of(record, "lead").content))["result"] == "Code finished"
        assert [tool for _, _, tool in cards.requested] == ["run_subagent", "run_subagent"]
        assert len([job for job in conversation.runtime.retained_jobs() if job.depth == 1]) == 4
        for text in ("First review", "Second review", "First research", "Second research"):
            assert text in _request_text(conversation, "code")
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_a_steered_lead_can_steer_its_own_running_subagent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Steering releases a managed call so the lead can use its handle to steer its child."""
    conversation = _Conversation(tmp_path, monkeypatch, _swarm_config())
    steer = tool_call("steer_subagent", "redirect")
    research_started, steering_sent, child_steered = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def hold_first_plan() -> None:
        research_started.set()
        await child_steered.wait()

    async def redirect() -> None:
        child = delegation_child(_child_job(conversation, "research"))
        message = "Work on the revision"
        assert message in _request_text(conversation, "code")
        assert '"job_id"' in _request_text(conversation, "code")
        steer["function"]["arguments"] = json.dumps({"subagent_id": child.subagent_id, "message": message})

    async def after_steer() -> None:
        steering_sent.set()
        await child_steered.wait()

    await conversation.open(
        calls(_spawn("research")),
        [Await(redirect), *calls(steer)],
        [Await(after_steer), *_job_action(conversation, "research")],
        answer("Lead done"),
    )
    _script(
        conversation,
        research=ScriptedModel(
            [
                [Await(hold_first_plan), *answer("First plan")],
                answer("Revised plan"),
            ],
        ),
    )
    try:
        record = await conversation.reply(_delegate("lead", background_after=0), answer("Chat free"))
        handle = json.loads(str(answer_of(record, "lead").content))
        await _wait_until_awaited(conversation, "research", requests=1)
        await asyncio.wait_for(research_started.wait(), JOB_TEST_TIMEOUT)
        steered = await conversation.reply(
            calls(
                tool_call("steer_subagent", "steer", subagent_id=handle["subagent_id"], message="Work on the revision"),
            ),
            answer("Steered"),
        )
        assert '"status": "queued"' in str(answer_of(steered, "steer").content)
        await asyncio.wait_for(steering_sent.wait(), JOB_TEST_TIMEOUT)
        child_steered.set()
        await wait_for_status(conversation.runtime, handle["job_id"], "completed")
        assert "Work on the revision" in _request_text(conversation, "research")
        assert "Revised plan" in _request_text(conversation, "code")
    finally:
        await conversation.close()


@pytest.mark.asyncio
async def test_workers_of_different_leads_exchange_messages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker can discover, message and hear back from a worker its lead did not start."""
    config = _swarm_config()
    config.agents["leader"].delegate_to = ["code", "research"]
    conversation = _Conversation(tmp_path, monkeypatch, config)
    await conversation.open(calls(_spawn("review")), answer("Code done"))
    started, listed = asyncio.Barrier(2), asyncio.Barrier(2)
    outbound = tool_call("send_peer_message", "ping")
    inbound = tool_call("send_peer_message", "pong")

    def list_step() -> list:
        return [Await(started.wait), *calls(tool_call("list_peers", "list"))]

    def check_listing(agent: str, other: str, parent: str, call: dict, text: str) -> None:
        request = conversation.agents.models[agent].requests[1]
        result = next(message for message in request.messages if message.role == "tool")
        listing = json.loads(str(result.content))
        peer = next(peer for peer in listing["peers"] if peer["agent"] == other)
        assert peer == {
            "id": delegation_child(_child_job(conversation, other)).subagent_id,
            "agent": other,
            "title": "",
            "started_by": delegation_child(_child_job(conversation, parent)).subagent_id,
            "state": "running",
        }
        assert {tool.name for tool in request.tools} >= {"list_peers", "send_peer_message", "wait_for_peer_message"}
        own = delegation_child(_child_job(conversation, agent)).subagent_id
        own_parent = delegation_child(_child_job(conversation, "code" if agent == "review" else "research"))
        assert listing["you"] == {"id": own, "started_by": own_parent.subagent_id}
        assert all(
            own not in str(message.content) for message in conversation.agents.models[agent].requests[0].messages
        )
        call["function"]["arguments"] = json.dumps({"to": peer["id"][:8], "text": text})

    async def review_list() -> None:
        check_listing("review", "reader", "research", outbound, "Is the report ready?")
        await listed.wait()

    async def reader_list() -> None:
        check_listing("reader", "review", "code", inbound, "The report is ready.")
        await listed.wait()

    async def read_ping() -> None:
        sender = delegation_child(_child_job(conversation, "review")).subagent_id
        assert f'[MESSAGE from review {sender}, ""]\nIs the report ready?' in _request_text(conversation, "reader")

    _script(
        conversation,
        research=ScriptedModel([calls(_spawn("reader")), answer("Research done")]),
        review=ScriptedModel(
            [
                list_step(),
                [Await(review_list), *calls(outbound)],
                calls(tool_call("wait_for_peer_message", "wait", wait_seconds=2)),
                answer("Review done"),
                answer("Review done"),
            ],
        ),
        reader=ScriptedModel(
            [
                list_step(),
                [Await(reader_list), *calls(tool_call("wait_for_peer_message", "wait", wait_seconds=2))],
                [Await(read_ping), *calls(inbound)],
                answer("Reader done"),
            ],
        ),
    )
    try:
        await conversation.reply(
            calls(_spawn("code", background_after=0), _spawn("research", background_after=0)),
            answer("Chat free"),
        )
        await wait_for_status(conversation.runtime, _child_job(conversation, "research").job_id, "completed")
        await wait_for_status(conversation.runtime, _child_job(conversation, "code").job_id, "completed")
        assert _child_job(conversation, "review").status == _child_job(conversation, "reader").status == "completed"
        sender = delegation_child(_child_job(conversation, "reader")).subagent_id
        assert f'[MESSAGE from reader {sender}, ""]\nThe report is ready.' in _request_text(conversation, "review")
        assert '"status": "queued"' in _request_text(conversation, "reader")
        assert not {"list_peers", "send_peer_message", "wait_for_peer_message"} & {
            tool.name for tool in conversation.agents.models["leader"].requests[0].tools
        }
    finally:
        await conversation.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["message", "timeout", "stop"])
async def test_peer_wait_ends_without_polling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    """A waiting worker makes no model calls until a message or timeout, and can be stopped."""
    config = _swarm_config()
    config.agents["leader"].delegate_to = ["code", "review"]
    conversation = _Conversation(tmp_path, monkeypatch, config)
    first_request = asyncio.Event()
    wait = tool_call("wait_for_peer_message", "wait", wait_seconds=0.01 if reason == "timeout" else JOB_TEST_TIMEOUT)

    async def announce() -> None:
        first_request.set()

    await conversation.open([Await(announce), *calls(wait)], answer("Done"))
    send = tool_call("send_peer_message", "send")

    async def address_waiting_peer() -> None:
        assert len(conversation.agents.models["code"].requests) == 1
        child = delegation_child(_child_job(conversation, "code"))
        send["function"]["arguments"] = json.dumps({"to": child.subagent_id, "text": "Peer wakes coder"})

    _script(
        conversation,
        review=ScriptedModel(
            [
                [Await(address_waiting_peer), *calls(send)],
                answer("Sent"),
            ],
        ),
    )
    try:
        await conversation.reply(calls(_spawn("code", background_after=0)), answer("Chat free"))
        await asyncio.wait_for(first_request.wait(), JOB_TEST_TIMEOUT)
        job = _child_job(conversation, "code")
        if reason == "stop":
            await conversation.reply(
                calls(tool_call("job", "stop", action="cancel", job_id=job.job_id)),
                answer("Stopped"),
            )
            await wait_for_status(conversation.runtime, job.job_id, "cancelled")
            assert len(conversation.agents.models["code"].requests) == 1
        else:
            if reason == "message":
                await conversation.reply(calls(_spawn("review")), answer("Chat done"))
            await wait_for_status(conversation.runtime, job.job_id, "completed")
            assert len(conversation.agents.models["code"].requests) == 2
            assert {"message": "Peer wakes coder", "timeout": "No message arrived before the timeout."}[reason] in (
                _request_text(conversation, "code")
            )
    finally:
        await conversation.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope",
    ["thread", "requester", "silent", "workflow", "sandbox", "ended", "finishing", "revoked"],
)
async def test_peer_lookup_respects_conversation_and_live_grants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
) -> None:
    """A real turn cannot list or message an unavailable peer even with its exact ID."""
    config = _swarm_config()
    config.agents["leader"].delegate_to = ["code", "review"]
    other = "@other:example.org"
    with_responder_access(config, "code", users=[DELEGATING_REQUESTER, other])
    conversation = _Conversation(tmp_path, monkeypatch, config)
    held, entered = asyncio.Event(), asyncio.Event()
    revoked = False

    def grant(job: BackgroundJob) -> JobGrant:
        return "denied" if revoked and job.tool_name == "code" else "allowed"

    async def block() -> None:
        entered.set()
        await held.wait()

    conversation.grant = grant
    if scope == "finishing":

        async def hold_finished(event: RunEvent) -> None:
            if isinstance(event, RunFinished) and event.record.agent_id == "code":
                await block()
            await delegation_lifecycle.observe_child_event(event)

        monkeypatch.setattr(ai, "observe_child_event", hold_finished)
        await conversation.open(answer("Done"))
    else:
        await conversation.open([Await(block), *answer("Done")])
    owner = {
        "thread": replace(_IDENTITY, thread_id="$other", resolved_thread_id="$other"),
        "requester": replace(_IDENTITY, requester_id=other),
    }.get(scope, _IDENTITY)
    try:
        await conversation.reply(
            calls(_spawn("code", background_after=0)),
            answer("Chat free"),
            owner=owner,
            silent=scope == "silent",
        )
        await asyncio.wait_for(entered.wait(), JOB_TEST_TIMEOUT)
        job = _child_job(conversation, "code")
        child = delegation_child(job)
        if scope == "ended":
            held.set()
            await wait_for_status(conversation.runtime, job.job_id, "completed")
        elif scope == "revoked":
            revoked = True
        elif scope in {"workflow", "sandbox"}:
            # Keep a live mailbox to prove the lookup also checks the job's isolation mode.
            field = {"workflow": "workflow_run_id", "sandbox": "worker_sandbox"}[scope]
            await conversation.runtime.save_adapter(job.job_id, child=job.adapter["child"] | {field: "isolated"})
        _script(
            conversation,
            review=ScriptedModel(
                [
                    calls(
                        tool_call("list_peers", "list"),
                        tool_call("send_peer_message", "send", to=child.subagent_id, text="Do not deliver"),
                    ),
                    answer("Review done"),
                ],
            ),
        )
        await conversation.reply(calls(_spawn("review")), answer("Chat done"))
        text = _request_text(conversation, "review")
        assert '"peers": []' in text
        assert "No running subagent here has that ID. Use list_peers." in text
        assert '"status": "queued"' not in text
    finally:
        await conversation.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("delivered", [True, False])
async def test_peer_pending_limits_are_per_sender(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    delivered: bool,
) -> None:
    """One full sender cannot stop a second worker from writing to the same receiver."""
    config = _swarm_config()
    config.agents["leader"].delegate_to = ["code", "review", "research"]
    if not delivered:
        config.agents["code"].max_tool_calls_per_turn = 1
    conversation = _Conversation(tmp_path, monkeypatch, config)
    ready, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        ready.set()
        await release.wait()

    draft = answer("First answer")
    prefix = [] if delivered else [calls(tool_call("unavailable_tool", str(i))) for i in range(2)]
    await conversation.open(*prefix, [draft[0], Await(hold), *draft[1:]], answer("Second complete answer"))
    try:
        await conversation.reply(calls(_spawn("code", background_after=0)), answer("Chat free"))
        await asyncio.wait_for(ready.wait(), JOB_TEST_TIMEOUT)
        receiver = _child_job(conversation, "code")
        to = delegation_child(receiver).subagent_id
        _script(
            conversation,
            review=ScriptedModel(
                [
                    calls(*(tool_call("send_peer_message", str(i), to=to, text=f"Review note {i}.") for i in range(6))),
                    answer("Done"),
                ],
            ),
            research=ScriptedModel(
                [
                    calls(tool_call("send_peer_message", "research", to=to, text="Research note.")),
                    answer("Done"),
                ],
            ),
        )
        await conversation.reply(calls(_spawn("review"), _spawn("research")), answer("Chat done"))
        assert _request_text(conversation, "review").count('"status": "queued"') == 5
        assert "already have 5 pending messages" in _request_text(conversation, "review")
        assert '"status": "queued"' in _request_text(conversation, "research")
        if not delivered:
            steer = tool_call("steer_subagent", "steer", subagent_id=to, message="Parent note.")
            receipt = await conversation.reply(calls(steer), answer("Steered"))
            assert json.loads(str(answer_of(receipt, "steer").content))["status"] == "queued"
        release.set()
        await wait_for_status(conversation.runtime, receiver.job_id, "completed")
        read = await conversation.reply(
            calls(tool_call("job", "read", action="wait", job_id=receiver.job_id)),
            answer("Read"),
        )
        report = json.loads(str(answer_of(read, "read").content))
        if delivered:
            text = _runtime_text(conversation, "code")
            assert "give the complete final answer again" in text
            assert "Research note." in text
            assert report["result"] == "Second complete answer"
        else:
            assert report["result"] == "First answer"
            assert report["runtime"]["undelivered_steers"] == 1
        events = [
            json.loads(line)
            for log in tmp_path.glob("agents/code/workspace/.mindroom/delegations/*/*/events.jsonl")
            for line in log.read_text(encoding="utf-8").splitlines()
        ]
        notes = [event["data"] for event in events if event["kind"] == "peer_message"]
        assert len(notes) == 6
        assert all(note["delivered"] == delivered for note in notes)
        assert {note["caller_agent_name"] for note in notes} == {"review", "research"}
    finally:
        await conversation.close()
