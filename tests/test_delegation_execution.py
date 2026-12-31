"""Inline subagents run and settle through the real agent loop."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest

from mindroom.agent_loop.tools import MAX_CONSECUTIVE_TOOL_FAILURES
from mindroom.ai import ai_response
from mindroom.ai_runtime import EMPTY_RESPONSE_NOTICE, queued_message_signal_context
from mindroom.approval import manager as approval_manager
from mindroom.config.agent import AgentConfig, AgentPrivateConfig, TeamConfig
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.main import Config
from mindroom.config.models import BackgroundToolJobsConfig, CompactionConfig, DefaultsConfig, ModelConfig, ModelPricing
from mindroom.constants import subagent_sessions_dir
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation import activity, direct, lifecycle
from mindroom.delegation.background import delegation_child
from mindroom.delegation.lifecycle import authorize_delegation
from mindroom.delegation.sessions import load_retained_subagent_turn
from mindroom.delegation.state import DelegationChild, child_execution_identity
from mindroom.delegation.storage import open_child_storage
from mindroom.event_journal.approval_calls import BackgroundApprovalDecision
from mindroom.history.storage import append_compaction_chunk, new_scope_session, read_chunk_basis
from mindroom.history.summary_message import compaction_summary_text, is_compaction_summary
from mindroom.history.types import HistoryScope
from mindroom.llm.errors import ProviderError
from mindroom.llm.events import ToolProgress
from mindroom.llm.messages import Message
from mindroom.llm.provider import ReasoningDelta, TurnCompleted
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.prompts import QUEUED_MESSAGE_NOTICE_TEXT
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.schema import quote_identifier
from mindroom.session_storage.store import ConversationStore, persist_to
from mindroom.tool_jobs.instances import pin_background_tool_jobs, release_background_tool_jobs
from mindroom.tool_jobs.runtime import register_background_runtime
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.access_schema_support import with_responder_access
from tests.approval_continuation_helpers import repeats_each_request
from tests.delegation_helpers import (
    RECALLED_MEMORY,
    ScriptedAgents,
    _delegate_runtime_context,
    _runtime_paths,
    approval_calls_for,
    approval_executor,
    default_delegation_executor,
    offered_tools,
    recall_memories,
    registered_metadata_probe_tool,
    registered_report_tool,
    respond,
    respond_team,
    resume,
    subagent_id_from_result,
)
from tests.fakes.scripted_model import Await, ScriptedModel, ScriptStep, answer, calls, tool_call, usage
from tests.fakes.summary_model import formatted_summary, summary_model
from tests.identity_helpers import entity_ids
from tests.providers.golden_support import pipeline_provider
from tests.support.turn_mocks import make_turn_context
from tests.test_delegation_approval_ownership import _job_stack
from tests.test_delegation_direct_audit import _identity
from tests.tool_approval_helpers import gated_functions
from tests.tool_job_helpers import (
    DelegatingLeader,
    JobApprovalCards,
    NewerMessageWaits,
    answer_of,
    job_child,
    tool_job_runtime,
)
from tests.usage_helpers import counted_total

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from pathlib import Path

    from mindroom.ai import AIStreamChunk
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelRequest
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.types import ConversationSession
    from mindroom.usage.storage import IndependentUsageKind

REQUESTER = "@alice:example.org"


@pytest.mark.parametrize("has_feed", [False, True], ids=["no-feed", "failing-usage"])
def test_live_usage_is_lazy_and_does_not_escape_a_feed_failure(
    monkeypatch: pytest.MonkeyPatch,
    has_feed: bool,
) -> None:
    """Pricing is only for a live feed, whose publication must not fail the child."""
    child = job_child()
    record = RunRecord(run_id=child.run_id, session_id=child.session_id)
    observation = lifecycle.ChildRunObservation(child, Mock(), running=record)
    feed = Mock(spec=activity.ActivityFeed) if has_feed else None
    monkeypatch.setattr(activity.ActivityFeed, "find", lambda _id: feed)
    price = Mock(side_effect=ValueError("malformed usage"))
    failure_log = Mock()
    monkeypatch.setattr(lifecycle, "child_own_usage", price)
    monkeypatch.setattr(lifecycle, "logger", SimpleNamespace(exception=failure_log))

    lifecycle._publish_usage(observation, Config())

    assert price.call_count == failure_log.call_count == int(has_feed)


def _config(paths: RuntimePaths, *, child_tools: Sequence[str] = ("report",), gate_delegation: bool = False) -> Config:
    """Return the leader that delegates to ``code``, which may delegate to itself; ``write_report`` needs approval."""
    rules = [{"match": "write_report", "action": "require_approval"}]
    if gate_delegation:
        rules.append({"match": "run_subagent", "action": "require_approval"})
    config = with_responder_access(
        Config(
            agents={
                "leader": AgentConfig(display_name="Leader", delegate_to=["code"]),
                "code": AgentConfig(display_name="Code", tools=list(child_tools), delegate_to=["code"]),
            },
            defaults=DefaultsConfig(tools=[]),
            memory={"backend": "none"},
            # A configured model the child's ``switch_thread_model`` calls can switch to.
            models={"default": ModelConfig(provider="openai", id="test-model")},
            tool_approval={"rules": rules},
            # Keep delegations inline unless a test explicitly sets up a job.
            background_tool_jobs=BackgroundToolJobsConfig(enabled=False),
        ),
        "code",
        users=[REQUESTER],
    )
    entity_ids(config, paths)
    return config


def _leader_identity() -> ToolExecutionIdentity:
    return ToolExecutionIdentity("matrix", "leader", REQUESTER, "!room:example.org", "$thread", "$thread", "parent")


def _provider_failure(text: str) -> Await:
    async def fail() -> None:
        raise ProviderError(text, provider="Synthetic")

    return Await(fail)


def _record_files(tmp_path: Path) -> list[dict[str, object]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(tmp_path.glob("agents/*/workspace/.mindroom/delegations/*/*/run.json"))
    ]


def _record_events(tmp_path: Path) -> list[dict[str, object]]:
    [path] = tmp_path.glob("agents/*/workspace/.mindroom/delegations/*/*/events.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _parent_record(config: Config, paths: RuntimePaths, identity: ToolExecutionIdentity, run_id: str) -> RunRecord:
    record = create_session_storage("leader", config, paths, identity).get_run(run_id)
    assert isinstance(record, RunRecord)
    return record


def _child_identity(child: DelegationChild) -> ToolExecutionIdentity:
    return ToolExecutionIdentity("matrix", "code", REQUESTER, "!room:example.org", None, None, child.session_id)


def _retained_children(paths: RuntimePaths) -> list[DelegationChild]:
    return [
        DelegationChild.from_dict(json.loads(path.read_text())["child"])
        for path in subagent_sessions_dir(paths).glob("*.json")
    ]


def _child_record(child: DelegationChild, config: Config, paths: RuntimePaths) -> RunRecord:
    record = create_session_storage("code", config, paths, _child_identity(child)).get_run(child.run_id)
    assert isinstance(record, RunRecord)
    return record


@pytest.mark.asyncio
@pytest.mark.parametrize("feed", [True, False], ids=["feed", "no-feed"])
async def test_a_call_resumed_after_its_approval_keeps_its_first_start_in_the_caller_s_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    feed: bool,
) -> None:
    """The approved job child reports the original tool start, even without a live feed."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    config.background_tool_jobs.enabled = True
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "child", agent_name="code", task="Report")), answer("Done")],
    )
    code = ScriptedModel([calls(tool_call("write_report", "held")), answer("Child done")])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)
    clock = SimpleNamespace(now=100.0)
    for module in (activity, lifecycle):
        monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: clock.now))
    snapshots: list[activity.SubagentSnapshot] = []
    monkeypatch.setattr(lifecycle, "_subagent_sink", lambda *_args: snapshots.append if feed else None)
    progress: list[str] = []
    monkeypatch.setattr(lifecycle, "report_tool_progress", progress.append)
    with registered_report_tool():
        async with _job_stack(config, paths, monkeypatch) as jobs, asyncio.TaskGroup() as tasks:
            parent = tasks.create_task(
                respond(
                    "leader",
                    "Delegate",
                    config=config,
                    runtime_paths=paths,
                    identity=jobs.owner,
                ),
            )
            _, card = await jobs.next_card()
            clock.now = 10_900.0
            await jobs.decide(card)
    result = parent.result()
    assert isinstance(result, str)
    assert result.endswith("Done")
    # The final report includes activity after resume, not merely the notice published before the card.
    assert progress[-1].endswith("Child done")
    assert [line for line in progress[-1].splitlines() if line.startswith("Calling")] == [
        "Calling write_report (started 00:01:40 UTC)",
    ]
    if feed:
        assert {item.started_at for snapshot in snapshots for item in snapshot.items if item.kind == "tool"} == {100.0}
        assert [(item.started_at, item.ended_at) for item in snapshots[-1].items if item.kind == "tool"] == [
            (100.0, 10_900.0),
        ]
    else:
        assert not snapshots


@pytest.mark.asyncio
async def test_the_parent_stream_masks_a_long_key_in_child_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parent gets progress for its delegation call without exposing a child's oversized key."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    config.tool_approval.rules = []
    identity = _leader_identity()
    key = "-----BEGIN PRIVATE KEY-----\n" + "\n".join("A" * 64 for _ in range(50)) + "\n-----END PRIVATE KEY-----"
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")),
            answer("parent result"),
        ],
    )
    code = ScriptedModel([calls(tool_call("write_report", "same-call")), answer(key)])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)
    reports: list[ToolProgress] = []

    async def collect(event: AIStreamChunk) -> None:
        if isinstance(event, ToolProgress):
            reports.append(event)

    runtime = _delegate_runtime_context(config, paths, execution_identity=identity)
    turn = replace(
        make_turn_context("leader", session_id=identity.session_id, run_id="parent-run"),
        prompt="delegate",
        execution_identity=runtime.execution_identity,
    )
    with registered_report_tool(), tool_runtime_context(runtime):
        result = await ai_response(turn, paths, config, on_update=collect)

    assert result.text.endswith("parent result")
    assert reports[-1].tool_call_id == "delegate-0"
    assert reports[-1].text.endswith("***redacted***")
    assert all("BEGIN PRIVATE KEY" not in report.text and "A" * 64 not in report.text for report in reports)


@pytest.mark.asyncio
async def test_an_approved_call_reads_the_run_metadata_of_the_run_it_resumes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The call an approval resumes reads the paused run's metadata, as the call would have in the turn it paused."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    identity = replace(_leader_identity(), agent_name="code")
    ScriptedAgents(
        {"code": ScriptedModel([calls(tool_call("write_report", "write-call")), answer("Written.")])},
    ).install(monkeypatch)
    with registered_metadata_probe_tool() as probe:
        paused = await respond("code", "Write", config=config, runtime_paths=paths, identity=identity, run_id="run")
        assert isinstance(paused, PausedAttempt)
        result = await resume(
            approval_executor(config, paths),
            paused,
            approval_calls_for(paused, default_agent="code", toolkit_names={"write_report": "report"}),
            agent_name="code",
            identity=identity,
            config=config,
            runtime_paths=paths,
            decisions={"write-call": True},
        )

    assert isinstance(result, CompletedApprovalRun)
    [metadata] = probe.seen
    assert metadata["room_id"] == identity.room_id


@pytest.mark.asyncio
async def test_a_fresh_child_hands_its_parent_the_record_its_run_ended_with_not_its_stored_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The parent and the child's audit record read what the child's run handed over, not the row stored for it."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=())
    identity = _leader_identity()
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")),
            answer("Parent done"),
        ],
    )
    ScriptedAgents({"leader": leader, "code": ScriptedModel([answer("Report written")])}).install(monkeypatch)

    def planting_persist_to(
        store: ConversationStore,
        session: ConversationSession,
        *,
        replays: Callable[[AnyRunRecord], bool] | None = None,
        usage_kind: IndependentUsageKind | None = None,
        on_saved: Callable[[AnyRunRecord], Awaitable[None]] | None = None,
    ) -> Callable[[AnyRunRecord], Awaitable[None]]:
        persist = persist_to(store, session, replays=replays, usage_kind=usage_kind, on_saved=on_saved)

        async def plant(record: AnyRunRecord) -> None:
            # Stands in for a stored row that differs from the record the child's run handed over.
            if isinstance(record, RunRecord) and record.agent_id == "code" and record.status is RunStatus.completed:
                record = replace(record, content="Planted answer")
            await persist(record)

        return plant

    monkeypatch.setattr("mindroom.run_storage.persist_to", planting_persist_to)

    await respond("leader", "delegate", config=config, runtime_paths=paths, identity=identity, run_id="parent-run")

    parent = _parent_record(config, paths, identity, "parent-run")
    [child] = _retained_children(paths)
    assert _child_record(child, config, paths).content == "Planted answer"
    result = next(message.content for message in parent.messages if message.tool_call_id == "delegate-0")
    assert isinstance(result, str)
    assert json.loads(result)["result"] == "Report written"
    [record] = _record_files(tmp_path)
    assert record["output"] == "Report written"


@pytest.mark.asyncio
async def test_a_delegated_child_hands_over_the_failing_tool_diagnostic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report the breaker as the reason for failure, not as the child's partial answer."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    config.tool_approval.rules = []
    identity = _leader_identity()
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")),
            answer("parent result"),
        ],
    )
    code = ScriptedModel(
        [
            calls(tool_call("write_report", f"report-{i}"), content="I will write it." if i == 0 else None)
            for i in range(MAX_CONSECUTIVE_TOOL_FAILURES + 2)
        ],
    )
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)

    async def write_report(_self: object) -> str:
        """Fail to write a report."""
        msg = "Could not write: api_key=example-secret"
        raise RuntimeError(msg)

    with registered_report_tool() as report:
        monkeypatch.setattr(report, "write_report", write_report)
        await respond("leader", "delegate", config=config, runtime_paths=paths, identity=identity, run_id="parent-run")

    parent = _parent_record(config, paths, identity, "parent-run")
    [child] = _retained_children(paths)
    assert child.status == "failed"
    assert child.runtime_facts["stop_reason"] == "failing_tool"
    result = next(message.content for message in parent.messages if message.tool_call_id == "delegate-0")
    delivered = json.loads(result)["result"]
    cause, partial = delivered.split("\n\nPartial text (not a final answer):\n")
    assert cause.startswith("Stopped: tool write_report failed")
    assert "Could not write" in cause
    assert "example-secret" not in result
    assert partial == "I will write it."


@pytest.mark.asyncio
async def test_a_child_that_fails_continuing_after_its_own_child_hands_its_parent_the_run_s_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child whose continuation after a grandchild fails settles from that run's record, as a failed first run does."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=())
    identity = _leader_identity()
    failure = "provider connection lost: api_key=example-secret"
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")),
            answer("parent result"),
        ],
    )
    # The child delegates, the grandchild answers, and the child's continuation fails.
    code = ScriptedModel(
        [
            calls(tool_call("run_subagent", "nested-0", agent_name="code", task="Nested report")),
            answer("grandchild result"),
            [_provider_failure(failure)],
        ],
    )
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)

    await respond("leader", "delegate", config=config, runtime_paths=paths, identity=identity, run_id="parent-run")

    parent = _parent_record(config, paths, identity, "parent-run")
    result = next(message.content for message in parent.messages if message.tool_call_id == "delegate-0")
    assert isinstance(result, str)
    assert json.loads(result)["result"].startswith("provider connection lost: api_key=")
    assert "example-secret" not in result
    child, grandchild = sorted(_retained_children(paths), key=lambda child: child.depth)
    assert (child.parent_tool_call_id, grandchild.parent_tool_call_id) == ("delegate-0", "nested-0")
    assert grandchild.result == "grandchild result"
    stored = _child_record(child, config, paths)
    # The loop's own record stands: nothing rewrote the failed run's row after it was stored.
    assert stored.status is RunStatus.error
    assert stored.error is not None
    assert stored.error.startswith("provider connection lost: api_key=")
    # The grandchild's answer stands on the child's own call.
    assert [(tool.tool_call_id, tool.is_paused) for tool in stored.tools or ()] == [("nested-0", False)]
    [record_dir] = (
        path.parent
        for path in tmp_path.glob("agents/*/workspace/.mindroom/delegations/*/*/run.json")
        if json.loads(path.read_text(encoding="utf-8"))["task"] == "Write report"
    )
    record = json.loads((record_dir / "run.json").read_text(encoding="utf-8"))
    assert (record["status"], record["error"]) == ("failed", stored.error)
    assert record["usage"] is not None
    events = [json.loads(line) for line in (record_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    *_, output = (event for event in events if event["kind"] == "output")
    assert output["data"] == {"content": stored.error}


def test_detached_delegate_retains_inline_execution() -> None:
    """Detached callers cannot take ownership of Matrix approvals."""
    from mindroom.tool_system.authoring import Toolkit  # noqa: PLC0415

    async def run_subagent(agent_name: str, task: str) -> str:
        return f"{agent_name}: {task}"

    toolkit = Toolkit(name="delegate", tools=[run_subagent])
    functions = gated_functions(toolkit, Config(), registered_tool_name="delegate", resumable=False)
    assert functions["run_subagent"].gate is None


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [False, True])
async def test_inline_delegation_uses_the_parent_policy_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approved: bool,
) -> None:
    """One approval waits on the parent call itself; denial never starts the child."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=(), gate_delegation=True)
    identity = _leader_identity()
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "policy-gated", agent_name="code", task="Write report")), answer("Done")],
    )
    child = ScriptedModel([answer("Child answer")])
    ScriptedAgents({"leader": leader, "code": child}).install(monkeypatch)

    paused = await respond("leader", "delegate", config=config, runtime_paths=paths, identity=identity)
    assert isinstance(paused, PausedAttempt)
    assert not child.requests
    [card] = approval_calls_for(paused, default_agent="leader", toolkit_names={"run_subagent": "delegate"})
    assert (card.tool_call_id, card.tool_name) == ("policy-gated", "run_subagent")
    result = await resume(
        approval_executor(config, paths),
        paused,
        (card,),
        agent_name="leader",
        identity=identity,
        config=config,
        runtime_paths=paths,
        decisions={card.tool_call_id: approved},
        denial_reasons={card.tool_call_id: "Requester declined"} if not approved else None,
    )
    assert isinstance(result, CompletedApprovalRun)
    assert len(child.requests) == int(approved)
    [tool_result] = [message for message in leader.requests[-1].messages if message.tool_call_id == card.tool_call_id]
    assert ("Child answer" if approved else "Requester declined") in str(tool_result.content)


@pytest.mark.asyncio
async def test_inline_siblings_run_concurrently_without_child_approval_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both children reach the model before either returns, without being offered an approval-gated tool."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    leader = ScriptedModel(
        [
            calls(*(tool_call("run_subagent", task, agent_name="code", task=task) for task in ("First", "Second"))),
            answer("Done"),
        ],
    )
    both_started = asyncio.Event()
    started = 0

    async def wait_for_sibling() -> None:
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), 5)

    child = ScriptedModel([[Await(wait_for_sibling), *answer(text)] for text in ("First answer", "Second answer")])
    ScriptedAgents({"leader": leader, "code": child}).install(monkeypatch)
    with registered_report_tool() as report:
        result = await respond("leader", "delegate", config=config, runtime_paths=paths, identity=_leader_identity())
        assert report.written == []

    assert isinstance(result, str)
    assert result.endswith("\n\nDone")
    assert len(child.requests) == 2
    assert all("write_report" not in tools for tools in offered_tools(child))
    results = [message for message in leader.requests[-1].messages if message.role == "tool"]
    assert {message.tool_call_id for message in results} == {"First", "Second"}
    assert Counter(json.loads(str(message.content))["result"] for message in results) == Counter(
        ["First answer", "Second answer"],
    )


@pytest.mark.asyncio
async def test_team_member_delegates_inline_with_jobs_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The member receives its child's answer, and the team receives the member's answer."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=())
    config.teams["squad"] = TeamConfig(display_name="Squad", role="Coordinate", agents=["leader"])
    entity_ids(config, paths)
    team = ScriptedModel(
        [calls(tool_call("delegate_task_to_member", "member", member_id="leader", task="Ask code")), answer("Done")],
    )
    member = ScriptedModel(
        [calls(tool_call("run_subagent", "child", agent_name="code", task="Help")), answer("Member answer")],
    )
    child = ScriptedModel([answer("Child answer")])
    ScriptedAgents({"leader": member, "code": child}, team=team).install(monkeypatch)
    identity = replace(_leader_identity(), agent_name="squad")
    result = await respond_team("squad", "Delegate", config=config, runtime_paths=paths, identity=identity)
    assert isinstance(result, str)
    assert result.endswith("\n\nDone")
    assert len(child.requests) == 1
    assert "Child answer" in str(member.requests[-1].messages[-1].content)
    assert team.requests[-1].messages[-1].content == "Member answer"


@pytest.mark.asyncio
async def test_a_later_provider_batch_must_get_its_own_delegation_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even an identical delegation from the next model request needs a new gate decision."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=(), gate_delegation=True)
    identity = _leader_identity()
    delegation = tool_call("run_subagent", "same-id", agent_name="code", task="Write report")
    leader = ScriptedModel([calls(delegation), calls(delegation), answer("Parent done")])
    code = ScriptedModel([answer("First child done"), answer("Second child done")])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)

    paused = await respond(
        "leader",
        "delegate",
        config=config,
        runtime_paths=paths,
        identity=identity,
        run_id="parent-run",
    )
    assert isinstance(paused, PausedAttempt)
    [first_card] = paused.tools
    result = await _approve_the_parent_s_delegation_call(config, paths, paused, "approval")

    assert isinstance(result, PausedAttempt)
    [second_card] = result.tools
    assert first_card.tool_call_id == second_card.tool_call_id == "same-id"
    assert first_card.tool_args == second_card.tool_args
    assert second_card.pause_id is not None
    assert second_card.pause_id != first_card.pause_id
    [child] = _retained_children(paths)
    assert child.status == "completed"
    assert len(code.requests) == 1


@pytest.mark.asyncio
async def test_inline_fork_does_not_run_if_storage_changes_at_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reload after admission must not send the fork's task without its history."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=())
    live = config
    context = replace(
        _delegate_runtime_context(config, paths, execution_identity=_leader_identity()),
        config_provider=lambda: live,
    )
    owner = context.execution_identity
    code = ScriptedModel([answer("Source evidence"), answer("Must not run")])
    providers = ScriptedAgents({"leader": ScriptedModel([]), "code": code})
    providers.install(monkeypatch)
    toolkit = DelegateTools(
        "leader",
        paths,
        config,
        tmp_path,
        owner,
        delegation_executor=default_delegation_executor(),
    )
    leader = DelegatingLeader(config, paths, owner, providers)

    start = lifecycle.start_child_turn

    async def reload(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401 - forward the start arguments
        await start(*args, **kwargs)
        nonlocal live
        live = config.model_copy(deep=True)
        live.agents["code"].private = AgentPrivateConfig(per="user", root="private_notes")

    with tool_runtime_context(context):
        source = subagent_id_from_result(await toolkit.run_subagent("Research", agent_name="code"))
        monkeypatch.setattr(direct, "start_child_turn", reload)
        call = tool_call("run_subagent", "fork", task="Branch", agent_name="code", fork_of=source)
        reply = await leader.reply(calls(call), answer("Done"))
    assert len(code.requests) == 1
    assert "Subagent storage scope changed; start a new subagent." in str(answer_of(reply, "fork").content)


def test_workflow_grant_authorizes_without_delegate_to(tmp_path: Path) -> None:
    """A workflow child needs the caller's workflow tool, not a self entry in delegate_to."""
    paths = _runtime_paths(tmp_path)
    with_workflow = Config(
        agents={
            "leader": AgentConfig(display_name="Leader", tools=["workflow"]),
            "child": AgentConfig(display_name="Child"),
        },
        defaults=DefaultsConfig(tools=[]),
    )
    without_workflow = Config(
        agents={"leader": AgentConfig(display_name="Leader")},
        defaults=DefaultsConfig(tools=[]),
    )
    identity = _identity()
    options = {"runtime_paths": paths, "execution_identity": identity, "depth": 0}

    with tool_runtime_context(_delegate_runtime_context(with_workflow, paths, execution_identity=identity)):
        granted = authorize_delegation(
            "leader",
            "leader",
            "task",
            config=with_workflow,
            grant="workflow",
            **options,
        )
        other_agent = authorize_delegation(
            "leader",
            "child",
            "task",
            config=with_workflow,
            grant="workflow",
            **options,
        )
        delegate_rule = authorize_delegation("leader", "leader", "task", config=with_workflow, **options)
    with tool_runtime_context(_delegate_runtime_context(without_workflow, paths, execution_identity=identity)):
        revoked = authorize_delegation(
            "leader",
            "leader",
            "task",
            config=without_workflow,
            grant="workflow",
            **options,
        )

    assert isinstance(granted, Config)
    assert other_agent == "Cannot delegate to 'child': it is no longer an allowed target."
    assert isinstance(delegate_rule, str)
    assert isinstance(revoked, str)


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_workflow_grant_runs_for_requester_the_caller_already_serves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A workflow child copying the caller itself keeps the access the caller already serves.

    A requester may reach a team member only through the team's access, which this check would refuse.
    """
    monkeypatch.setattr("mindroom.delegation.lifecycle.is_sender_allowed_for_responder", lambda *_args: False)
    paths = _runtime_paths(tmp_path)
    config = Config(
        agents={"leader": AgentConfig(display_name="Leader", tools=["workflow"], delegate_to=["leader"])},
        defaults=DefaultsConfig(tools=[]),
    )
    identity = _identity()
    options = {"config": config, "runtime_paths": paths, "execution_identity": identity, "depth": 0}

    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
        workflow = authorize_delegation("leader", "leader", "task", grant="workflow", **options)
        delegate = authorize_delegation("leader", "leader", "task", **options)

    assert isinstance(workflow, Config)
    assert delegate == "Cannot delegate to 'leader': that agent is not allowed to reply to you."


def _cut_off_turn(call_id: str) -> list[ScriptStep]:
    """Return a response the output limit cut off while it requested ``run_subagent``."""
    *steps, completed = calls(tool_call("run_subagent", call_id, agent_name="code", task="Cut off"))
    assert isinstance(completed, TurnCompleted)
    return [*steps, replace(completed, stop_reason="output_limit")]


# A switch of the current response to the model it runs on, which ends the attempt for a continuation.
_SWITCH = tool_call("thread_model", "call-switch", action="switch", model_name="default", when="after-toolcall")


def _child_turn_usage(tmp_path: Path, config: Config, paths: RuntimePaths) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return the input and output tokens the leader's child's ``run.json`` reports and those the ledger counts for it."""
    _parent_record(config, paths, _leader_identity(), "parent-run")
    [child] = _retained_children(paths)
    [record] = (record for record in _record_files(tmp_path) if record["delegation_id"] == child.delegation_id)
    usage = record["usage"]
    assert isinstance(usage, dict)
    storage = create_session_storage("code", config, paths, _child_identity(child))
    return (usage["input_tokens"], usage["output_tokens"]), counted_total(storage, child.session_id)


def _run_usage_events(tmp_path: Path) -> list[tuple[int, int]]:
    """Return the input and output tokens of each ``usage`` event of the child's ``events.jsonl``."""
    return [
        (event["data"]["input_tokens"], event["data"]["output_tokens"])  # type: ignore[index]
        for event in _record_events(tmp_path)
        if event["kind"] == "usage"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("attempts", ["empty_retry", "model_switch", "switch_then_retry"])
async def test_a_child_record_reports_the_usage_of_every_attempt_its_turn_ran(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attempts: str,
) -> None:
    """A child whose empty answer was retried, or whose model switch continued, reports every attempt, as counted.

    Each ``usage`` event of ``events.jsonl`` stays the usage of the one attempt it records.
    """
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=("thread_model",))
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")), answer("Parent done")],
    )
    spent = {
        "empty_retry": [answer("", usage(100, 5))],
        "model_switch": [calls(_SWITCH, metrics=usage(100, 5))],
        "switch_then_retry": [calls(_SWITCH, metrics=usage(100, 5)), answer("", usage(40, 2))],
    }[attempts]
    code = ScriptedModel([*spent, answer("Report written", usage(120, 9))])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)

    await respond(
        "leader",
        "delegate",
        config=config,
        runtime_paths=paths,
        identity=_leader_identity(),
        run_id="parent-run",
        joined_room=attempts != "empty_retry",
    )

    per_attempt = [(100, 5), (40, 2), (120, 9)] if attempts == "switch_then_retry" else [(100, 5), (120, 9)]
    assert _run_usage_events(tmp_path) == per_attempt
    reported, counted = _child_turn_usage(tmp_path, config, paths)
    assert counted == (sum(tokens[0] for tokens in per_attempt), sum(tokens[1] for tokens in per_attempt))
    assert reported == counted


async def _approve_the_parent_s_delegation_call(
    config: Config,
    paths: RuntimePaths,
    paused: PausedAttempt,
    approval_id: str,
) -> CompletedApprovalRun | PausedAttempt:
    """Approve the parent's gated delegation through an executor built from the persisted pause."""
    identity = _leader_identity()
    [tool] = paused.tools
    call_id = tool.tool_call_id
    return await resume(
        approval_executor(config, paths),
        paused,
        approval_calls_for(
            paused,
            default_agent="leader",
            toolkit_names={tool.tool_name: "delegate" for tool in paused.tools},
        ),
        agent_name="leader",
        identity=identity,
        config=config,
        runtime_paths=paths,
        decisions={call_id: True},
        approval_id=approval_id,
    )


def _seed_folded_lookup(store: ConversationStore, session_id: str) -> None:
    """Place one completed, summary-covered tool result outside the approved run's in-memory folds."""
    scope = HistoryScope(kind="agent", scope_id="code")
    run = RunRecord(
        run_id="previous-turn",
        session_id=session_id,
        agent_id="code",
        status=RunStatus.completed,
        messages=[Message(role="tool", tool_name="probe", tool_call_id="on-disk", content="Earlier raw output")],
    )
    session = new_scope_session(session_id=session_id, scope=scope)
    store.save_run(session, run, record_usage=False)
    basis = read_chunk_basis(store, session, [run], previous_summary=None)
    assert basis is not None
    assert append_compaction_chunk(
        store,
        session=session,
        basis=basis,
        included_run_ids=(run.run_id,),
        summary="Earlier work summarized.",
    )


def _lookup_result(request: ModelRequest, call_id: str) -> str:
    [result] = [message.get_content_string() for message in request.messages if message.tool_call_id == call_id]
    return result


@pytest.mark.asyncio
async def test_an_approval_resume_can_recall_its_live_fold_across_delegation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only this approved run's own in-memory folds stay recallable during delegation."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=("report", "calculator", "compact_context"))
    config.models["default"].context_window = 48_000
    config.models["summary"] = ModelConfig(provider="openai", id="summary-model", context_window=48_000)
    config.defaults.compaction = CompactionConfig(enabled=False, model="summary", reserve_tokens=500)
    identity = replace(_leader_identity(), agent_name="code")
    store = create_session_storage("code", config, paths, identity)
    _seed_folded_lookup(store, "parent")
    expected_summary = formatted_summary("Recent work summarized.")
    summary = summary_model(expected_summary)
    code = ScriptedModel(
        [
            calls(tool_call("write_report", "write-call")),
            calls(tool_call("calculate", "local", action="add", a=40, b=2)),
            calls(tool_call("compact_context", "fold")),
            calls(
                tool_call("read_tool_output", "local-before", tool_call_id="local"),
                tool_call("read_tool_output", "disk-before", tool_call_id="on-disk"),
            ),
            calls(tool_call("run_subagent", "delegate", agent_name="code", task="Check work")),
            answer("Checked."),  # The delegated child has its own session.
            calls(
                tool_call("read_tool_output", "local-after", tool_call_id="local"),
                tool_call("read_tool_output", "disk-after", tool_call_id="on-disk"),
            ),
            answer("Done."),
        ],
    )
    ScriptedAgents({"code": code, "summary": summary}).install(monkeypatch)

    with registered_report_tool():
        paused = await respond("code", "Write", config=config, runtime_paths=paths, identity=identity, run_id="run")
        assert isinstance(paused, PausedAttempt)
        result = await resume(
            approval_executor(config, paths),
            paused,
            approval_calls_for(paused, default_agent="code", toolkit_names={"write_report": "report"}),
            agent_name="code",
            identity=identity,
            config=config,
            runtime_paths=paths,
            decisions={"write-call": True},
        )

    assert isinstance(result, CompletedApprovalRun)
    assert result.response_text.endswith("Done.")
    assert len(summary.requests) == 1
    after_fold = code.requests[3].messages
    summaries = [compaction_summary_text(message) for message in after_fold if is_compaction_summary(message)]
    assert expected_summary in summaries
    assert not any(message.role == "tool" and message.tool_call_id == "local" for message in after_fold)
    for request, phase in ((code.requests[4], "before"), (code.requests[-1], "after")):
        local = _lookup_result(request, f"local-{phase}")
        assert local.startswith("[tool_output tool_call_id=local")
        assert "42" in local
        assert _lookup_result(request, f"disk-{phase}").startswith("No retained tool output")


@pytest.mark.asyncio
@pytest.mark.parametrize("switch_after_approval", [False, True], ids=["fresh", "approval-resume"])
async def test_switched_child_keeps_its_requested_model_on_budget_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    switch_after_approval: bool,
) -> None:
    """The fallback is the running model, not the alias the next approval has to authorize."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=("report", "thread_model"))
    config.models["priced"] = ModelConfig(provider="openai", id="priced-model", pricing=ModelPricing(input=1, output=1))
    config.models["fallback"] = ModelConfig(provider="openai", id="fallback-model")
    config.agents["leader"].allowed_subagent_models = ["default", "priced"]
    config.budgets = BudgetsConfig(fallback_model="fallback", monthly_limit_usd=0)
    if switch_after_approval:
        # Even when the effective model stays the same, a switch changes the requested model.
        config.models["default"].pricing = ModelPricing(input=1, output=1)
    identity = _leader_identity()
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")), answer("Parent done")],
    )
    code = ScriptedModel(
        [
            *([calls(tool_call("write_report", "before-switch"))] if switch_after_approval else []),
            calls(tool_call("thread_model", "switch", action="switch", model_name="priced", when="after-toolcall")),
            calls(tool_call("write_report", "after-switch")),
            answer("Child done"),
        ],
    )
    agents = ScriptedAgents({"leader": leader, "code": code})
    agents.install(monkeypatch)
    config.background_tool_jobs.enabled = True
    instance = pin_background_tool_jobs(config, paths)
    runtime = await tool_job_runtime(paths.storage_root)
    register_background_runtime(paths, runtime)
    loop = asyncio.get_running_loop()
    cards = JobApprovalCards(loop.create_future(), runtime.journal)
    monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
    try:
        async with asyncio.timeout(10), asyncio.TaskGroup() as tasks:
            with registered_report_tool() as report:
                replying = tasks.create_task(
                    respond(
                        "leader",
                        "delegate",
                        config=config,
                        runtime_paths=paths,
                        identity=identity,
                        run_id="parent-run",
                        joined_room=True,
                    ),
                )
                models = [("default", "fallback")] if switch_after_approval else []
                for requested, effective in [*models, ("priced", "fallback")]:
                    await cards.posted.wait()
                    [child] = _retained_children(paths)
                    assert (child.requested_model_name, child.model_name) == (requested, effective)
                    decision = cards.decision
                    cards.decision = loop.create_future()
                    cards.posted.clear()
                    decision.set_result(BackgroundApprovalDecision("approved", None))
                assert isinstance(await replying, str)
                assert (
                    report.written
                    == ["written"] * len(cards.requested)
                    == ["written"] * (2 if switch_after_approval else 1)
                )
    finally:
        await runtime.shutdown()
        release_background_tool_jobs(paths, instance)
    assert "priced" not in agents.built_models
    assert agents.built_models[-1] == "fallback"


@pytest.mark.asyncio
async def test_a_subagent_works_until_its_own_request_carries_the_pause_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The notice a newer message adds after the parent's delegation batch never stops the subagent that batch runs.

    Only the run whose request carried the notice stops at its next calls: the subagent writes its report, reads the
    notice after its own batch, and answers.
    """
    paths = _runtime_paths(tmp_path)
    config = with_responder_access(
        Config(
            agents={
                "leader": AgentConfig(display_name="Leader", delegate_to=["code"]),
                "code": AgentConfig(display_name="Code", tools=["report"]),
            },
            defaults=DefaultsConfig(tools=[]),
            memory={"backend": "none"},
            models={"default": ModelConfig(provider="openai", id="test-model")},
            # The subagent runs inline in the parent's batch, under the reply's queued-message notices.
            background_tool_jobs=BackgroundToolJobsConfig(enabled=False),
        ),
        "code",
        users=[REQUESTER],
    )
    entity_ids(config, paths)
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")), answer("Paused.")],
    )
    code = ScriptedModel([calls(tool_call("write_report", "write-1")), answer("Report written")])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)

    with registered_report_tool() as report, queued_message_signal_context(NewerMessageWaits()):
        await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=_leader_identity(),
            run_id="parent-run",
        )

    assert report.written == ["written"]
    assert len(code.requests) == 2
    assert code.requests[1].messages[-1].content == QUEUED_MESSAGE_NOTICE_TEXT
    parent = _parent_record(config, paths, _leader_identity(), "parent-run")
    result = next(message.content for message in parent.messages if message.tool_call_id == "delegate-0")
    assert isinstance(result, str)
    assert "Report written" in result


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True], ids=["unwrapped", "pipeline"])
async def test_delegated_child_fails_on_reasoning_only_recitation_after_tool_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    wrapped: bool,
) -> None:
    """A child hitting reasoning-only RECITATION after a tool call settles as failed, never silent completion."""
    paths = _runtime_paths(tmp_path)
    config = with_responder_access(
        Config(
            agents={
                "leader": AgentConfig(display_name="Leader", delegate_to=["code"]),
                "code": AgentConfig(display_name="Code", tools=["report"]),
            },
            defaults=DefaultsConfig(tools=[]),
            memory={"backend": "none"},
            models={"default": ModelConfig(provider="openai", id="test-model")},
            background_tool_jobs=BackgroundToolJobsConfig(enabled=False),
        ),
        "code",
        users=[REQUESTER],
    )
    entity_ids(config, paths)
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")),
            answer("Child failed."),
        ],
    )
    code_model = ScriptedModel(
        [
            calls(tool_call("write_report", "write-1"), metrics=usage(10, 4)),
            [
                ReasoningDelta("Thinking before recitation..."),
                TurnCompleted(
                    message=Message(role="assistant", reasoning_content="Thinking before recitation..."),
                    stop_reason="content_filter",
                    raw_stop_reason="RECITATION",
                ),
            ],
        ],
    )
    child_provider = pipeline_provider(code_model) if wrapped else code_model
    ScriptedAgents({"leader": leader, "code": child_provider}).install(monkeypatch)

    with registered_report_tool() as report:
        await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=_leader_identity(),
            run_id="parent-run",
        )

    assert report.written == ["written"]
    parent = _parent_record(config, paths, _leader_identity(), "parent-run")
    [child] = _retained_children(paths)
    assert child.status == "failed"
    assert child.result is not None
    assert "RECITATION" in child.result
    assert "Agent completed the task but returned no content." not in child.result
    [parent_call] = [tool for tool in parent.tools or () if tool.tool_call_id == "delegate-0"]
    assert parent_call.is_error is True


@pytest.mark.asyncio
async def test_delegated_child_fails_after_exhausted_empty_response_retry_and_keeps_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two consecutive 0-tool empty child responses retry once, then settle as failed with multi-attempt usage."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=())
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Do work")), answer("Retry failed.")],
    )
    code = ScriptedModel([answer("", usage(100, 5)), answer("", usage(120, 9))])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)

    await respond(
        "leader",
        "delegate",
        config=config,
        runtime_paths=paths,
        identity=_leader_identity(),
        run_id="parent-run",
    )

    assert len(code.requests) == 2
    parent = _parent_record(config, paths, _leader_identity(), "parent-run")
    [child] = _retained_children(paths)
    assert child.status == "failed"
    assert child.result == EMPTY_RESPONSE_NOTICE
    [parent_call] = [tool for tool in parent.tools or () if tool.tool_call_id == "delegate-0"]
    assert parent_call.is_error is True
    reported, counted = _child_turn_usage(tmp_path, config, paths)
    assert counted == (220, 14)
    assert reported == counted


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["answered", "switched", "retried", "switched-before", "repaused", "nested"])
async def test_child_job_approval_records_all_attempt_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    """The audit sums the child's own attempts once, not the usage of a child it delegates to."""
    paths, identity = _runtime_paths(tmp_path), _leader_identity()
    config = _config(paths, child_tools=("report", "thread_model"))
    config.background_tool_jobs.enabled = True
    before = {
        "retried": [answer("", usage(100, 5))],
        "switched-before": [calls(_SWITCH, metrics=usage(100, 5))],
    }.get(path, [])
    first = calls(tool_call("write_report", "write"), content="Writing the report.", metrics=usage(10, 1))
    after = []
    if path == "nested":
        after.append(calls(tool_call("run_subagent", "nested", agent_name="code", task="Read"), metrics=usage(40, 4)))
        after.append(answer("Nested done", usage(200, 10)))
    if path != "answered":
        after.append(calls(_SWITCH, content="Switching models.", metrics=usage(20, 2)))
    if path == "repaused":
        after.append(calls(tool_call("write_report", "again"), metrics=usage(5, 1)))
    code = ScriptedModel([*before, first, *after, answer("Child done", usage(30, 3))])
    agents = ScriptedAgents({"code": code})
    agents.install(monkeypatch)
    with registered_report_tool() as report:
        async with (
            _job_stack(config, paths, monkeypatch, owner=identity, joined_room=path != "answered") as jobs,
            asyncio.TaskGroup() as tasks,
        ):
            leader = DelegatingLeader(config, paths, identity, agents)
            parent = tasks.create_task(
                leader.reply(
                    calls(tool_call("run_subagent", "delegate", agent_name="code", task="Write")),
                    answer("Done"),
                ),
            )
            job, card = await jobs.next_card()
            paused_child = await load_retained_subagent_turn(delegation_child(job), paths)
            assert paused_child is not None
            await jobs.decide(card)
            if path == "repaused":
                resumed_job, second = await jobs.next_card()
                assert resumed_job.job_id == job.job_id
                await jobs.decide(second)
            response = await asyncio.wait_for(parent, 10)
            assert json.loads(str(answer_of(response, "delegate").content))["result"] == "Child done"
    assert report.written == ["written"] * (2 if path == "repaused" else 1)
    assert len(code.requests) == len(before) + 2 + len(after)
    child = delegation_child(job)
    store = create_session_storage("code", config, paths, child_execution_identity(child))
    expected = {
        "answered": (40, 4),
        "switched": (60, 6),
        "retried": (160, 11),
        "switched-before": (160, 11),
        "repaused": (65, 7),
        "nested": (100, 10),
    }[path]
    [audit] = [record for record in _record_files(tmp_path) if record["delegation_id"] == child.delegation_id]
    reported = audit["usage"]
    assert isinstance(reported, dict)
    assert (reported["input_tokens"], reported["output_tokens"]) == counted_total(store, child.session_id) == expected
    if path == "switched":
        paused, final = store.list_runs(child.session_id)
        assert paused.run_id == paused_child.run_id != final.run_id
        assert paused.content == "Writing the report.\n\nSwitching models."
        assert final.content == "Child done"


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["fresh", "partial", "approved"])
async def test_child_job_reports_redacted_provider_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """Keep the provider's explanation, not its credential, in receipts and child audit artifacts."""
    paths, identity = _runtime_paths(tmp_path), _leader_identity()
    config = _config(paths)
    config.background_tool_jobs.enabled = True
    partial = "I will look into it."
    before = {
        "partial": [calls(tool_call("no_such_tool", "missing"), content=partial, metrics=usage(10, 1))],
        "approved": [calls(tool_call("write_report", "write"), metrics=usage(10, 1))],
    }.get(phase, [])
    code = ScriptedModel([*before, [_provider_failure("provider connection lost: api_key=example-secret")]])
    agents = ScriptedAgents({"code": code})
    agents.install(monkeypatch)
    with registered_report_tool() as report:
        async with _job_stack(config, paths, monkeypatch, owner=identity) as jobs, asyncio.TaskGroup() as tasks:
            leader = DelegatingLeader(config, paths, identity, agents)
            parent = tasks.create_task(
                leader.reply(
                    calls(tool_call("run_subagent", "delegate", agent_name="code", task="Write")),
                    answer("Done"),
                ),
            )
            if phase == "approved":
                _, card = await jobs.next_card()
                await jobs.decide(card)
            response = await asyncio.wait_for(parent, 10)
    assert report.written == (["written"] if phase == "approved" else [])
    result = answer_of(response, "delegate").content
    assert isinstance(result, str)
    assert json.loads(result)["result"].startswith("Delegation to 'code' failed: provider connection lost: api_key=")
    assert "example-secret" not in result
    assert (f"Partial text (not a final answer):\n{partial}" in json.loads(result)["result"]) is (phase == "partial")
    [audit] = _record_files(tmp_path)
    assert audit["status"] == "failed"
    assert str(audit["error"]).startswith("provider connection lost: api_key=")
    assert "example-secret" not in json.dumps(audit)
    events = _record_events(tmp_path)
    assert "example-secret" not in json.dumps(events)
    *_, output = (event for event in events if event["kind"] == "output")
    assert output["data"] == {"content": str(audit["error"]).partition("\n\nPartial text")[0]}
    if phase == "approved":
        assert audit["usage"] is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", ["default", "alternate"])
async def test_child_job_rechecks_its_switched_model_at_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    allowed: str,
) -> None:
    """Approval checks the paused attempt's selected model, not the original delegation argument."""
    paths, identity = _runtime_paths(tmp_path), _leader_identity()
    config = _config(paths, child_tools=("report", "thread_model"))
    config.background_tool_jobs.enabled = True
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate-model")
    config.agents["leader"].allowed_subagent_models = ["default", "alternate"]
    code = ScriptedModel(
        [calls(tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall"))],
    )
    alternate = ScriptedModel([calls(tool_call("write_report", "write")), answer("Child resumed")])
    agents = ScriptedAgents({"code": code, "alternate": alternate})
    agents.install(monkeypatch)
    with registered_report_tool() as report:
        async with (
            _job_stack(config, paths, monkeypatch, owner=identity, joined_room=True) as jobs,
            asyncio.TaskGroup() as tasks,
        ):
            leader = DelegatingLeader(config, paths, identity, agents)
            parent = tasks.create_task(
                leader.reply(
                    calls(tool_call("run_subagent", "delegate", agent_name="code", task="Write", model="default")),
                    answer("Done"),
                ),
            )
            job, card = await jobs.next_card()
            paused_child = await load_retained_subagent_turn(delegation_child(job), paths)
            assert paused_child is not None
            assert paused_child.requested_model_name == "alternate"
            assert report.written == []
            config.agents["leader"].allowed_subagent_models = [allowed]
            await jobs.decide(card)
            response = await asyncio.wait_for(parent, 10)
    result = str(answer_of(response, "delegate").content)
    assert len(code.requests) == 1
    if allowed == "alternate":
        assert report.written == ["written"]
        assert "Child resumed" in result
        assert len(alternate.requests) == 2
        assert agents.built_models[-1] == "alternate"
    else:
        assert report.written == []
        assert len(alternate.requests) == 1
        assert "Cannot delegate: model is not allowed. Allowed models: default." in result
        assert "alternate" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [2, 3, 5])
async def test_child_job_keeps_its_model_budget_and_fold_across_approval_and_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
) -> None:
    """The resumed run and replacement use one budget, and neither reopens summary-covered output."""
    paths, identity = _runtime_paths(tmp_path), _leader_identity()
    config = _config(paths, child_tools=("report", "thread_model"))
    config.background_tool_jobs.enabled = True
    config.agents["code"].max_model_calls_per_turn = limit
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate-model")
    switch = tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall")
    code = ScriptedModel(
        [
            calls(tool_call("write_report", "write")),
            *([calls(tool_call("read_tool_output", "before", tool_call_id="on-disk"))] if limit == 5 else []),
            calls(switch, content="Report written."),
        ],
    )
    alternate = ScriptedModel(
        [
            calls(tool_call("read_tool_output", "after", tool_call_id="on-disk"), content="On the new model."),
            answer("Child done"),
        ],
    )
    agents = ScriptedAgents({"code": code, "alternate": alternate})
    agents.install(monkeypatch)
    with registered_report_tool() as report:
        async with (
            _job_stack(config, paths, monkeypatch, owner=identity, joined_room=True) as jobs,
            asyncio.TaskGroup() as tasks,
        ):
            leader = DelegatingLeader(config, paths, identity, agents)
            parent = tasks.create_task(
                leader.reply(
                    calls(tool_call("run_subagent", "delegate", agent_name="code", task="Write")),
                    answer("Done"),
                ),
            )
            job, card = await jobs.next_card()
            child = delegation_child(job)
            store = create_session_storage("code", config, paths, child_execution_identity(child))
            if limit == 5:
                _seed_folded_lookup(store, child.session_id)
            await jobs.decide(card)
            await asyncio.wait_for(parent, 10)
    assert report.written == ["written"]
    assert len(code.requests) + len(alternate.requests) == limit
    assert ("alternate" in agents.built_models) is (limit > 2)
    records = [record for record in store.list_runs(child.session_id) if record.run_id != "previous-turn"]
    assert [record.model_calls for record in records] == {2: [2], 3: [2, 3], 5: [3, 5]}[limit]
    assert records[-1].status is RunStatus.completed
    if limit == 5:
        assert _lookup_result(code.requests[-1], "before").startswith("No retained tool output")
        assert _lookup_result(alternate.requests[-1], "after").startswith("No retained tool output")


@pytest.mark.asyncio
async def test_child_job_does_not_rebuild_after_its_session_disappears(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Approval cannot run a tool when the child's stored session is gone."""
    paths, identity = _runtime_paths(tmp_path), _leader_identity()
    config = _config(paths)
    config.background_tool_jobs.enabled = True
    code = ScriptedModel([calls(tool_call("write_report", "write")), answer("Do not resume")])
    agents = ScriptedAgents({"code": code})
    agents.install(monkeypatch)
    with registered_report_tool() as report:
        async with _job_stack(config, paths, monkeypatch, owner=identity) as jobs, asyncio.TaskGroup() as tasks:
            leader = DelegatingLeader(config, paths, identity, agents)
            parent = tasks.create_task(
                leader.reply(
                    calls(tool_call("run_subagent", "delegate", agent_name="code", task="Write")),
                    answer("Done"),
                ),
            )
            job, card = await jobs.next_card()
            child = delegation_child(job)
            store = create_session_storage("code", config, paths, child_execution_identity(child))
            with store.transaction(write=True, session_id=child.session_id) as connection:
                connection.execute(
                    f"DELETE FROM {quote_identifier(store.names.sessions)} WHERE session_id = ?",  # noqa: S608
                    (child.session_id,),
                )
            assert not store.has_session(child.session_id)
            builds = list(agents.built_models)
            await jobs.decide(card)
            response = await asyncio.wait_for(parent, 10)
    assert agents.built_models == builds
    assert not report.written
    assert len(code.requests) == 1
    assert "Delegated run no longer has its paused approval checkpoint" in str(answer_of(response, "delegate").content)


@pytest.mark.asyncio
async def test_fork_copies_history_once_after_its_approval_and_keeps_it_through_the_childs_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The call gate binds the fork source; only the approved fork copies history, once."""
    paths, identity = _runtime_paths(tmp_path), _leader_identity()
    config = _config(paths)
    config.background_tool_jobs.enabled = True
    code = ScriptedModel([answer("Source evidence"), calls(tool_call("write_report", "write")), answer("Branched")])
    leader_model = ScriptedModel(
        [
            calls(tool_call("run_subagent", "source", agent_name="code", task="Research")),
            answer("Source ready"),
        ],
    )
    agents = ScriptedAgents({"leader": leader_model, "code": code})
    agents.install(monkeypatch)

    async def reply(run_id: str) -> str | PausedAttempt:
        return await respond("leader", "Delegate", config=config, runtime_paths=paths, identity=identity, run_id=run_id)

    with registered_report_tool() as report:
        async with _job_stack(config, paths, monkeypatch, owner=identity) as jobs, asyncio.TaskGroup() as tasks:
            assert isinstance(await reply("source-run"), str)
            [source] = _retained_children(paths)
            fork_args = {"fork_of": source.subagent_id[:8], "task": "Branch"}
            leader_model = ScriptedModel(
                [
                    calls(tool_call("run_subagent", "omitted", **fork_args)),
                    answer("Omitted"),
                    calls(
                        tool_call(
                            "run_subagent",
                            "fork",
                            agent_name="code",
                            **{**fork_args, "fork_of": source.subagent_id},
                        ),
                    ),
                    answer("Done"),
                ],
            )
            ScriptedAgents({"leader": leader_model, "code": code}).install(monkeypatch)
            assert isinstance(await reply("omitted-run"), str)
            omitted = answer_of(_parent_record(config, paths, identity, "omitted-run"), "omitted")
            assert omitted.content == "Cannot fork subagent: it runs as 'code'; pass agent_name=\"code\"."
            config.tool_approval.rules.append(
                ApprovalRuleConfig(
                    match="run_subagent",
                    arguments={"agent_name": "code"},
                    action="require_approval",
                ),
            )
            store = open_child_storage(config, paths, child_execution_identity(source))
            gated = await reply("fork-run")
            assert isinstance(gated, PausedAttempt)
            assert gated.tools[0].call.tool_args == {**fork_args, "fork_of": source.subagent_id, "agent_name": "code"}
            assert len(code.requests) == 1
            assert [sid for sid, _ in store.list_updated_sessions(since=0)] == [source.session_id]
            approved = tasks.create_task(_approve_the_parent_s_delegation_call(config, paths, gated, "allow-fork"))
            job, card = await jobs.next_card()
            fork = delegation_child(job)
            assert {sid for sid, _ in store.list_updated_sessions(since=0)} == {source.session_id, fork.session_id}
            assert fork.forked_from_subagent_id == source.subagent_id
            await jobs.decide(card)
            assert isinstance(await asyncio.wait_for(approved, 10), CompletedApprovalRun)
    assert report.written == ["written"]
    assert "Branched" in str(answer_of(_parent_record(config, paths, identity, "fork-run"), "fork").content)
    assert [
        m.content
        for run in store.list_runs(fork.session_id)
        for m in run.messages
        if m.role == "assistant" and not m.tool_calls
    ] == ["Source evidence", "Branched"]
    for request in code.requests[1:]:
        assert [m.content for m in request.messages if m.role == "assistant" and not m.tool_calls] == [
            "Source evidence",
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["output-limit", "provider-error"])
async def test_inline_delegation_preserves_the_parents_hooks_and_finished_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ends: str,
) -> None:
    """The same run keeps its hooks and both completed delegation results when its provider fails."""
    paths, identity = _runtime_paths(tmp_path), _leader_identity()
    config = _config(paths, child_tools=())
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "first", agent_name="code", task="Summarize")),
            *([_cut_off_turn("cut-1"), _cut_off_turn("cut-2")] if ends == "output-limit" else []),
            calls(tool_call("run_subagent", "second", agent_name="code", task="Review")),
            _cut_off_turn("cut-3") if ends == "output-limit" else [_provider_failure("provider connection lost")],
            answer("Should not retry"),
        ],
    )
    code = ScriptedModel([answer("Summary"), answer("Review")])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)
    text = await respond(
        "leader",
        "Delegate",
        config=config,
        runtime_paths=paths,
        identity=identity,
        run_id="parent-run",
    )
    assert isinstance(text, str)
    assert ("output limit" if ends == "output-limit" else "provider connection lost") in text.lower()
    assert len(leader.requests) == (5 if ends == "output-limit" else 3)
    assert len(code.requests) == 2
    if ends == "provider-error":
        stored = _parent_record(config, paths, identity, "parent-run")
        replay = next(message.content for message in stored.messages if message.role == "assistant")
        assert isinstance(replay, str)
        assert replay.startswith("(turn failed before completion; 2 tool call(s) had finished)")


@pytest.mark.asyncio
async def test_approved_child_with_a_refused_switch_answers_without_starting_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A switch refused by the tool-call budget does not start a fresh attempt after the child answers."""
    paths, identity = _runtime_paths(tmp_path), _leader_identity()
    config = _config(paths, child_tools=("report", "thread_model"))
    config.background_tool_jobs.enabled = True
    config.agents["code"].max_tool_calls_per_turn = 1
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate-model")
    switch = tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall")
    code = ScriptedModel(
        [
            calls(tool_call("write_report", "write")),
            calls(switch),
            answer("Child done"),
            answer("Started again"),
        ],
    )
    agents = ScriptedAgents({"code": code})
    agents.install(monkeypatch)
    with registered_report_tool() as report:
        async with _job_stack(config, paths, monkeypatch, owner=identity) as jobs, asyncio.TaskGroup() as tasks:
            leader = DelegatingLeader(config, paths, identity, agents)
            parent = tasks.create_task(
                leader.reply(
                    calls(tool_call("run_subagent", "delegate", agent_name="code", task="Write")),
                    answer("Done"),
                ),
            )
            _, card = await jobs.next_card()
            await jobs.decide(card)
            response = await asyncio.wait_for(parent, 10)
    assert report.written == ["written"]
    assert len(code.requests) == 3
    assert "alternate" not in agents.built_models
    [audit] = _record_files(tmp_path)
    assert audit["output"] == "Child done"
    assert json.loads(str(answer_of(response, "delegate").content))["result"] == "Child done"


@pytest.mark.asyncio
async def test_blocking_inline_delegation_keeps_the_exact_parent_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blocking reply keeps recalled memory in place when the child hands back its result."""
    paths, identity = _runtime_paths(tmp_path), _leader_identity()
    config = _config(paths, child_tools=())
    recall_memories(monkeypatch)
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate", agent_name="code", task="Write")),
            answer("Parent done"),
        ],
    )
    ScriptedAgents({"leader": leader, "code": ScriptedModel([answer("Report written")])}).install(monkeypatch)
    result = await respond("leader", "Delegate", config=config, runtime_paths=paths, identity=identity)
    assert isinstance(result, str)
    assert "Parent done" in result
    first, second = leader.requests
    assert RECALLED_MEMORY in str(first.messages[-1].content)
    assert repeats_each_request(leader.requests)
    assert [message.role for message in second.messages[len(first.messages) :]] == ["assistant", "tool"]
