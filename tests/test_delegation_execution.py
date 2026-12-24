"""Durable delegated runs retain exact parent waits across child approvals, on the owned loop.

A parent reply that delegates pauses on the externally executed ``run_subagent`` call; the delegation driver runs
the child, asks for the child's approvals through the parent's cards, and continues the parent with the child's
result through ``resume_agent``. These tests drive real replies (``ai_response``) and the production approval
execution with one scripted model per agent.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Never
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.agent_loop.tools import MAX_CONSECUTIVE_TOOL_FAILURES
from mindroom.agents import create_agent as agents_create_agent
from mindroom.ai import run_delegated_child_response
from mindroom.ai_runtime import EMPTY_RESPONSE_NOTICE, queued_message_signal_context
from mindroom.approval.response import require_ordered_pause_presentation
from mindroom.approval.tool_approval import evaluate_tool_approval
from mindroom.attachments.storage import register_local_attachment
from mindroom.config.agent import AgentConfig, AgentPrivateConfig, TeamConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.main import Config
from mindroom.config.models import BackgroundToolJobsConfig, CompactionConfig, DefaultsConfig, ModelConfig, ModelPricing
from mindroom.constants import subagent_sessions_dir
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation import activity, execution, lifecycle
from mindroom.delegation.cost import SubagentCost, receipts_metadata, receiving_subagent_cost, stored_receipts
from mindroom.delegation.hooks import before_delegation
from mindroom.delegation.lifecycle import authorize_delegation
from mindroom.delegation.parent_updates import ParentChannelState, record_parent_update, serialize_parent_channel
from mindroom.delegation.records import DelegationRecordLocator, DelegationRecordOwner
from mindroom.delegation.recovery import cancel_approval_delegations, read_child_run
from mindroom.delegation.sessions import load_retained_subagent_turn, reserve_subagent_turn
from mindroom.delegation.state import DELEGATION_STATE_KEY, DelegationState, child_execution_identity
from mindroom.delegation.storage import open_child_storage
from mindroom.history.interrupted_replay import is_interrupted_replay_run
from mindroom.history.storage import append_compaction_chunk, new_scope_session, read_chunk_basis
from mindroom.history.types import HistoryScope
from mindroom.llm.errors import ModelOutputLimitError, ProviderError
from mindroom.llm.events import ToolCompleted
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import ReasoningDelta, TurnCompleted
from mindroom.llm.runs import RunRecord, RunRequirement, RunStatus, TeamRunRecord, ToolExecution
from mindroom.llm.usage import RunMetrics, TokenCounts
from mindroom.prompts import QUEUED_MESSAGE_NOTICE_TEXT
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.run_metadata_keys import SUBAGENT_COST_RUN_METADATA_KEY
from mindroom.session_storage.agent_storage import create_session_storage, create_state_storage
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.session_storage.schema import TableNames, quote_identifier
from mindroom.session_storage.store import ConversationStore, persist_to
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.progress import tool_progress_reporter
from mindroom.tool_system.runtime_context import append_tool_runtime_attachment_id, tool_runtime_context
from mindroom.tool_system.tool_function import ToolGate
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, agent_workspace_root_path
from tests import delegation_helpers
from tests.access_schema_support import with_responder_access
from tests.approval_continuation_helpers import (
    answered_calls,
    approval_continuation,
    decided_calls,
    repeats_each_request,
)
from tests.delegation_helpers import (
    RECALLED_MEMORY,
    ScriptedAgents,
    _delegate_runtime_context,
    _runtime_paths,
    _saved_approval_calls,
    approval_calls_for,
    approval_executor,
    default_delegation_executor,
    direct_failure_text,
    offered_tools,
    pause_parent,
    recall_memories,
    registered_hand_off_tool,
    registered_metadata_probe_tool,
    registered_report_tool,
    respond,
    respond_team,
    resume,
    subagent_id_from_result,
)
from tests.fakes.scripted_model import Await, ScriptedModel, ScriptStep, answer, calls, tool_call, usage
from tests.fakes.summary_model import summary_model
from tests.identity_helpers import entity_ids
from tests.providers.golden_support import pipeline_provider
from tests.support.sessions import record_store_threads
from tests.test_delegation_direct_audit import _identity
from tests.tool_approval_helpers import gated_functions
from tests.tool_job_helpers import DelegatingLeader, NewerMessageWaits, answer_of, job_child
from tests.usage_helpers import counted_total

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.delegation.activity import SubagentSnapshot
    from mindroom.delegation.state import DelegationChild
    from mindroom.llm.provider import ModelRequest
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.store import SaveOutcome
    from mindroom.session_storage.types import ConversationSession
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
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
            # These replies pause for approval and delegate through the native delegation driver.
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


def _child_script(*, nested: bool, retry: bool, siblings: int) -> list[list]:
    """Script the ``code`` model for every sibling: a gated ``write_report``, approved later, then its answer.

    A nested sibling delegates to another ``code`` first, which does the gated write; the same model answers both.
    A retried sibling answers nothing first, so the reply discards that run and tries again.
    """
    turns: list[list] = []
    for _ in range(siblings):
        if retry:
            turns.append(answer(""))
        if nested:
            turns.append(calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Nested report")))
        turns.append(calls(tool_call("write_report", "same-call")))
        turns.append(answer("child result"))
        if nested:
            turns.append(answer("child result"))
    return turns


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


def _child_record(child: DelegationChild, config: Config, paths: RuntimePaths) -> RunRecord:
    record = create_session_storage("code", config, paths, _child_identity(child)).get_run(child.run_id)
    assert isinstance(record, RunRecord)
    return record


def _distinct_markers(paused: PausedAttempt) -> int:
    """Return how many tool markers a pause shows, after checking that each names a different call."""
    call_ids = [entry.tool_call_id for entry in paused.tool_trace]
    assert len(call_ids) == len(set(call_ids)), call_ids
    assert paused.response_text.count("🔧") == len(call_ids)
    return len(call_ids)


@pytest.mark.asyncio
async def test_a_child_resume_whose_session_is_gone_stops_before_rebuilding_the_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An approved child whose stored session can no longer be loaded stops with that reason, its agent unbuilt."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    identity = _leader_identity()
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")),
            answer("parent result"),
        ],
    )
    code = ScriptedModel(_child_script(nested=False, retry=False, siblings=1))
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)
    executor = approval_executor(config, paths)

    with registered_report_tool() as report:
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        state = DelegationState.from_metadata(_parent_record(config, paths, identity, "parent-run").metadata)
        [child] = state.children
        call_id = str(state.pending_tools[0]["tool_call_id"])
        load_session = ConversationStore.load_session

        def child_session_gone(self: ConversationStore, session_id: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            return None if session_id == child.session_id else load_session(self, session_id, *args, **kwargs)

        monkeypatch.setattr(ConversationStore, "load_session", child_session_gone)
        built: list[str] = []
        create_agent = agents_create_agent

        def recorded_build(agent_name: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            built.append(agent_name)
            return create_agent(agent_name, *args, **kwargs)

        monkeypatch.setattr("mindroom.ai.create_agent", recorded_build)
        result = await resume(
            executor,
            paused,
            _saved_approval_calls(state),
            agent_name="leader",
            identity=identity,
            config=config,
            runtime_paths=paths,
            decisions={call_id: True},
            approval_id="card-0",
        )

    assert isinstance(result, CompletedApprovalRun)
    assert (built, report.written) == (["leader"], [])
    resumed = _parent_record(config, paths, identity, "parent-run")
    result_message = next(message.content for message in resumed.messages if message.tool_call_id == "delegate-0")
    assert isinstance(result_message, str)
    assert "Paused run's session is no longer available" in result_message


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["approve", "deny", "cancel", "cancel_removed", "cancel_completed", "revoke"])
@pytest.mark.parametrize(
    ("siblings", "nested", "retry"),
    [(1, False, False), (2, False, False), (1, True, False), (1, False, True)],
)
async def test_child_approval_survives_parent_reconstruction(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    siblings: int,
    nested: bool,
    retry: bool,
) -> None:
    """Approval pauses the child before its side effect and resumes the exact parent through the production resume."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    identity = _leader_identity()
    if outcome == "cancel_removed":
        config.agents["code"].private = AgentPrivateConfig(per="user", root="private_notes")
        config.agents["leader"].private = AgentPrivateConfig(per="user", root="private_notes")
    leader = ScriptedModel(
        [
            calls(
                *(
                    tool_call("run_subagent", f"delegate-{index}", agent_name="code", task="Write report")
                    for index in range(siblings)
                ),
            ),
            answer("parent result"),
        ],
    )
    code = ScriptedModel(_child_script(nested=nested, retry=retry, siblings=siblings))
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)
    executor = approval_executor(config, paths)

    with registered_report_tool() as report:
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        stored = _parent_record(config, paths, identity, "parent-run")
        state = DelegationState.from_metadata(stored.metadata)
        assert stored.status is RunStatus.paused
        assert report.written == []
        assert state.pending_agent_name == "code"
        assert paused.approval_agent_name == "code"
        # The card names the child's call under the delegation that owns it, ``delegation_id:call_id``, and a
        # nested child's call under every delegation between it and this parent.
        card_id = str(state.pending_tools[0]["tool_call_id"])
        assert card_id.startswith(f"{state.children[0].delegation_id}:")
        assert card_id.endswith(":same-call")
        assert card_id.count(":") == (2 if nested else 1)
        assert [tool.tool_call_id for tool in paused.tools] == [card_id]
        assert paused.toolkit_owners[("code", "write_report")] == "report"

        if outcome in {"cancel", "cancel_removed", "cancel_completed"}:
            original_config = config.model_copy(update={"agents": dict(config.agents)})
            child = state.children[0]
            child_identity = _child_identity(child)
            if outcome == "cancel_completed":
                # A crash after the child committed completion but before its parent and audit record saw it.
                storage = create_session_storage("code", config, paths, child_identity)
                session = storage.load_session(child.session_id)
                assert session is not None
                completed = deepcopy(storage.get_run(child.run_id))
                assert isinstance(completed, RunRecord)
                completed.status = RunStatus.completed
                completed.content = "Saved result"
                completed.messages.append(
                    Message(
                        role="assistant",
                        content="Saved result",
                        meta=MessageMeta(model=ModelProvenance("test-model", "test")),
                    ),
                )
                completed.tools = []
                storage.save_run(session, completed, record_usage=False)
            if outcome == "cancel_removed":
                config.agents.clear()
            threads = record_store_threads(monkeypatch, "get_run", "save_run", "patch_run_metadata")
            await cancel_approval_delegations(
                approval_continuation(
                    run_id="parent-run",
                    session_id="parent",
                    entity_name="leader",
                    room_id=identity.room_id,
                    thread_id=None,
                    requester_id=REQUESTER,
                    response_event_id="$response",
                    state="failing",
                    execution_identity=replace(
                        child_execution_identity(child),
                        agent_name="leader",
                        session_id="parent",
                    ),
                    delegation_storage_bindings=paused.delegation_storage_bindings,
                ),
                config=config,
                runtime_paths=paths,
                reason="Cancelled by requester",
            )
            # The parent's run is read and patched, and its child's read and saved, each in its database's lane.
            cancel_threads = {name: list(calls) for name, calls in threads.items()}
            assert cancel_threads["patch_run_metadata"]
            assert all(name.startswith("conversation-store") for names in cancel_threads.values() for name in names), (
                cancel_threads
            )
            expected = RunStatus.completed if outcome == "cancel_completed" else RunStatus.cancelled
            storage = create_session_storage("code", original_config, paths, child_identity)
            assert storage.get_run(child.run_id).status is expected  # type: ignore[union-attr]
            record = await DelegationRecordOwner(original_config, paths).reopen(
                DelegationRecordLocator.from_dict(child.record_locator),
            )
            run_file = json.loads((record.child_workspace / record.scoped_path / "run.json").read_text())
            assert run_file["status"] == ("completed" if outcome == "cancel_completed" else "cancelled")
            # The parent's stored state settles the child too, so no later entry asks about it again.
            parent_state = DelegationState.from_metadata(
                _parent_record(original_config, paths, identity, "parent-run").metadata,
            )
            assert [item.status for item in parent_state.children] == [run_file["status"]]
            assert parent_state.pending_child_id is None
            assert report.written == []
            return
        if outcome == "revoke":
            config.agents["leader"].delegate_to = []
        observed_ids: set[str] = set()
        child_loads: defaultdict[str, list[str]] = defaultdict(list)
        load_session = ConversationStore.load_session

        def recording_load(self: ConversationStore, session_id: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            child_loads[session_id].append(threading.current_thread().name)
            return load_session(self, session_id, *args, **kwargs)

        monkeypatch.setattr(ConversationStore, "load_session", recording_load)
        result: CompletedApprovalRun | PausedAttempt = paused
        shown = _distinct_markers(paused)
        for index in range(siblings):
            assert isinstance(result, PausedAttempt)
            stored = _parent_record(config, paths, identity, "parent-run")
            state = DelegationState.from_metadata(stored.metadata)
            call_id = str(state.pending_tools[0]["tool_call_id"])
            assert call_id not in observed_ids
            observed_ids.add(call_id)
            assert sum(child.status == "completed" for child in state.children) == index
            pending = next(child for child in state.children if child.status != "completed")
            earlier_loads = len(child_loads[pending.session_id])
            result = await resume(
                executor,
                result,
                _saved_approval_calls(state),
                agent_name="leader",
                identity=identity,
                config=config,
                runtime_paths=paths,
                decisions={call_id: outcome == "approve"},
                approval_id=f"card-{index}",
            )
            # A resumed child loads its stored session off the event loop, like a fresh child.
            resumed_loads = child_loads[pending.session_id][earlier_loads:]
            assert resumed_loads or outcome != "approve"
            assert all(name != threading.current_thread().name for name in resumed_loads), resumed_loads
            if isinstance(result, CompletedApprovalRun):
                break
            require_ordered_pause_presentation(result, show_tool_calls=True)
            # A sibling answered on an earlier entry keeps its one completed marker; nothing restarts or repeats.
            shown = _distinct_markers(result)
            assert any(
                entry.tool_call_id == call_id and entry.type == "tool_call_completed" for entry in result.tool_trace
            )
            assert len(report.written) == (index + 1 if outcome == "approve" else 0)
        assert isinstance(result, CompletedApprovalRun)
        assert result.response_text.endswith("parent result")
        # The last entry announces no call the last pause had not shown.
        assert result.response_text.count("🔧") == shown
        assert report.written == (["written"] * siblings if outcome == "approve" else [])
        resumed = _parent_record(config, paths, identity, "parent-run")
        assert resumed.status is RunStatus.completed
        assert resumed.content == "parent result"
        result_message = next(message.content for message in resumed.messages if message.tool_call_id == "delegate-0")
        assert isinstance(result_message, str)
        if outcome == "revoke":
            assert "Cannot delegate" in result_message
        else:
            assert "child result" in result_message
        # Every delegation call holds its child's answer as the external result the parent continued with.
        delegations = [tool for tool in resumed.tools or () if tool.tool_name == "run_subagent"]
        assert delegations
        assert all(tool.result for tool in delegations)
        assert all(not tool.is_paused for tool in resumed.tools or ())


@pytest.mark.asyncio
async def test_a_child_resumed_after_its_approval_reports_its_activity_as_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The approved call a resumed child runs, and what it says next, are its caller's progress, as a fresh child's are."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    identity = _leader_identity()
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")),
            answer("parent result"),
        ],
    )
    code = ScriptedModel([calls(tool_call("write_report", "same-call")), answer("child result")])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)
    reports: list[str] = []

    with registered_report_tool() as report:
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        with tool_progress_reporter(reports.append):
            result = await _approve_the_child_s_pending_call(config, paths, paused, "card-0")

    assert isinstance(result, CompletedApprovalRun)
    assert report.written == ["written"]
    assert re.fullmatch(r"\nCalling write_report \(started \d\d:\d\d:\d\d UTC\)\nchild result", reports[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize("feed", [True, False], ids=["feed", "no_feed"])
async def test_a_call_resumed_after_its_approval_keeps_its_first_start_in_the_caller_s_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    feed: bool,
) -> None:
    """The caller's progress names when the paused call was first announced, the start its feed row keeps.

    Without a feed, as when live frames are off, the progress names the same first start.
    """
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    identity = _leader_identity()
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")),
            answer("parent result"),
        ],
    )
    code = ScriptedModel([calls(tool_call("write_report", "same-call")), answer("child result")])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)
    clock = SimpleNamespace(now=100.0)
    fake_time = SimpleNamespace(time=lambda: clock.now)
    monkeypatch.setattr(lifecycle, "time", fake_time)
    monkeypatch.setattr(activity, "time", fake_time)
    snapshots: list[SubagentSnapshot] = []
    monkeypatch.setattr(lifecycle, "_subagent_sink", lambda *_: snapshots.append if feed else None)
    reports: list[str] = []
    monkeypatch.setattr(lifecycle, "report_tool_progress", reports.append)

    with registered_report_tool():
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        clock.now = 10_900.0
        result = await _approve_the_child_s_pending_call(config, paths, paused, "card-0")

    assert isinstance(result, CompletedApprovalRun)
    starts = [item.started_at for snapshot in snapshots for item in snapshot.items if item.kind == "tool"]
    assert set(starts) == ({100.0} if feed else set())
    if feed:
        ended_tools = [item for item in snapshots[-1].items if item.kind == "tool"]
        assert [(item.started_at, item.ended_at) for item in ended_tools] == [(100.0, 10_900.0)]
    calling = [line for report in reports for line in report.splitlines() if line.startswith("Calling")]
    assert calling
    assert set(calling) == {"Calling write_report (started 00:01:40 UTC)"}


@pytest.mark.asyncio
async def test_a_childs_activity_keeps_a_long_key_whole_for_its_caller_to_mask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child's report keeps a key longer than the shown output from its first line, so the caller can mask all of it."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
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
    reports: list[str] = []

    with registered_report_tool():
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        with tool_progress_reporter(reports.append):
            await _approve_the_child_s_pending_call(config, paths, paused, "card-0")

    assert reports[-1].endswith(key)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("before_the_pause", "after_the_call", "handed_over"),
    [
        pytest.param(None, "", "Agent returned no terminal answer.", id="no-text"),
        pytest.param(
            "The findings: three risks.",
            "",
            "Agent returned no terminal answer.\n\nPartial text (not a final answer):\nThe findings: three risks.",
            id="own-text",
        ),
        pytest.param(
            "The findings: three risks.",
            "The report is written.",
            "The report is written.",
            id="own-text-then-more",
        ),
    ],
)
async def test_a_child_resumed_after_its_approval_hands_its_parent_only_its_terminal_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    before_the_pause: str | None,
    after_the_call: str,
    handed_over: str,
) -> None:
    """A resumed child hands over its new final answer, or an explicitly unfinished result."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    identity = _leader_identity()
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")),
            answer("parent result"),
        ],
    )
    code = ScriptedModel(
        [calls(tool_call("write_report", "same-call"), content=before_the_pause), answer(after_the_call)],
    )
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)

    with registered_report_tool() as report:
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        result = await _approve_the_child_s_pending_call(config, paths, paused, "card-0")

    assert isinstance(result, CompletedApprovalRun)
    assert report.written == ["written"]
    resumed = _parent_record(config, paths, identity, "parent-run")
    result_message = next(message.content for message in resumed.messages if message.tool_call_id == "delegate-0")
    assert isinstance(result_message, str)
    projected = json.loads(result_message)["result"]
    if not after_the_call:
        projected = projected.removeprefix("Delegation to 'code' failed: ")
    assert projected == handed_over


@pytest.mark.asyncio
async def test_nested_child_handoff_survives_reconstructed_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the primary snapshot can grant a depth-2 handoff across approval resume."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    identity = _leader_identity()
    report_path = tmp_path / "report.txt"
    report_path.write_text("partial report")
    artifact = register_local_attachment(
        tmp_path,
        report_path,
        kind="file",
        room_id=identity.room_id,
        thread_id=identity.resolved_thread_id,
    )
    assert artifact is not None
    forged = register_local_attachment(
        tmp_path,
        report_path,
        kind="file",
        room_id=identity.room_id,
        thread_id=identity.resolved_thread_id,
    )
    assert forged is not None
    context_for_turn = delegation_helpers._delegate_runtime_context

    def with_storage(*args: Any, **kwargs: Any) -> ToolRuntimeContext:  # noqa: ANN401 - Delegate to the shared fixture.
        return replace(context_for_turn(*args, **kwargs), storage_path=tmp_path)

    async def seed_child_attachment() -> None:
        append_tool_runtime_attachment_id(artifact.attachment_id)

    async def check_nested_grant() -> None:
        context = get_tool_runtime_context()
        assert context is not None
        assert context.runtime_attachment_ids == [artifact.attachment_id]

    monkeypatch.setattr(delegation_helpers, "_delegate_runtime_context", with_storage)
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "outer", agent_name="code", task="Parent task")), answer("Leader done")],
    )
    code = ScriptedModel(
        [
            calls(tool_call("run_subagent", "inner", agent_name="code", task="Nested task")),
            [
                Await(seed_child_attachment),
                *calls(
                    tool_call(
                        "notify_parent",
                        "pre",
                        message="Before approval",
                        attachment_ids=[artifact.attachment_id],
                    ),
                ),
            ],
            calls(tool_call("write_report", "gated")),
            calls(tool_call("notify_parent", "post", message="After approval")),
            answer("Nested done"),
            [Await(check_nested_grant), *answer("Outer done")],
        ],
    )
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)
    with registered_report_tool() as report:
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        [outer] = DelegationState.from_metadata(_parent_record(config, paths, identity, "parent-run").metadata).children
        outer_store = create_session_storage("code", config, paths, child_execution_identity(outer))
        outer_run = outer_store.get_run(outer.run_id)
        assert outer_run is not None
        assert outer_run.metadata is not None
        [nested] = DelegationState.from_metadata(outer_run.metadata).children
        snapshot = json.loads((paths.storage_root / "subagent_sessions" / f"{nested.subagent_id}.json").read_text())
        assert snapshot["child_attachment_ids"] == [artifact.attachment_id]
        assert snapshot["parent_channel"]["attachment_ids"] == [artifact.attachment_id]
        forged_channel, _ = record_parent_update(
            ParentChannelState(),
            message="Forged handoff",
            attachment_ids=[forged.attachment_id],
            kind="update",
            created_at="2026-11-28T00:00:00+00:00",
        )
        tampered = outer_run.metadata[DELEGATION_STATE_KEY] | {
            "pending_parent_channel": serialize_parent_channel(forged_channel),
        }
        assert outer_store.patch_run_metadata(outer.session_id, outer.run_id, {DELEGATION_STATE_KEY: tampered})
        result = await _approve_the_child_s_pending_call(config, paths, paused, "card-0")
    assert isinstance(result, CompletedApprovalRun)
    assert report.written == ["written"]
    nested_result = next(str(m.content) for m in code.requests[-1].messages if m.tool_call_id == "inner")
    assert nested_result.count("Before approval") == 1
    assert "After approval" in nested_result
    assert artifact.attachment_id in nested_result
    assert forged.attachment_id not in nested_result
    assert "Forged handoff" not in nested_result
    outer_result = next(str(m.content) for m in leader.requests[-1].messages if m.tool_call_id == "outer")
    assert "Outer done" in outer_result
    assert "Before approval" not in outer_result
    assert artifact.attachment_id not in outer_result


@pytest.mark.asyncio
async def test_a_reply_whose_continuation_fails_records_every_delegation_it_answered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply that fails after two delegation continuations records both finished calls, from the failed run's record."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    identity = _leader_identity()
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Summarize")),
            calls(tool_call("run_subagent", "delegate-1", agent_name="code", task="Review")),
            [_provider_failure("provider connection lost")],
        ],
    )
    code = ScriptedModel([answer("summary"), answer("review")])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)

    text = await respond(
        "leader",
        "delegate",
        config=config,
        runtime_paths=paths,
        identity=identity,
        run_id="parent-run",
    )

    assert isinstance(text, str)
    assert "provider connection lost" in text
    stored = _parent_record(config, paths, identity, "parent-run")
    replay = next(message.content for message in stored.messages if message.role == "assistant")
    assert isinstance(replay, str)
    assert replay.startswith("(turn failed before completion; 2 tool call(s) had finished)")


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
async def test_an_approval_resume_that_pauses_on_a_call_nothing_answers_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resumed run that pauses on an externally executed call no approval asks about fails the resume.

    Only a delegation's call is answered outside the loop. A failed reply keeps what it did before the dead end.
    """
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    identity = replace(_leader_identity(), agent_name="code")
    ScriptedAgents(
        {"code": ScriptedModel([calls(tool_call("write_report", "write-call")), calls(tool_call("hand_off", "hand"))])},
    ).install(monkeypatch)

    with registered_hand_off_tool() as tools:
        paused = await respond("code", "Write", config=config, runtime_paths=paths, identity=identity, run_id="run")
        assert isinstance(paused, PausedAttempt)
        with pytest.raises(RuntimeError) as raised:
            await resume(
                approval_executor(config, paths),
                paused,
                approval_calls_for(paused, default_agent="code", toolkit_names={"write_report": "report"}),
                agent_name="code",
                identity=identity,
                config=config,
                runtime_paths=paths,
                decisions={"write-call": True},
            )

    assert tools.handed_off == []
    stored = create_session_storage("code", config, paths, identity).get_run("run")
    assert stored is not None
    assert stored.status is RunStatus.completed
    assert is_interrupted_replay_run(stored)
    # The resume fails naming the waiting call before the reply's continuation runs.
    assert str(raised.value) == "agent run 'run' paused on ['hand_off'] without an approval to ask for"


@pytest.mark.asyncio
async def test_a_blocking_pause_shows_the_delegation_answered_before_it_as_completed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply that pauses on its second child's approval shows its first delegation done, and the rest waiting."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    leader = ScriptedModel(
        [
            calls(
                tool_call("run_subagent", "delegate-0", agent_name="code", task="Summarize"),
                tool_call("run_subagent", "delegate-1", agent_name="code", task="Write report"),
            ),
        ],
    )
    code = ScriptedModel([answer("summary"), calls(tool_call("write_report", "same-call"))])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)

    with registered_report_tool() as report:
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=_leader_identity(),
            run_id="parent-run",
        )

    assert isinstance(paused, PausedAttempt)
    assert report.written == []
    [card] = paused.tools
    assert [(entry.tool_call_id, entry.type) for entry in paused.tool_trace] == [
        ("delegate-0", "tool_call_completed"),
        ("delegate-1", "tool_call_started"),
        (card.tool_call_id, "tool_call_started"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("change_placement", [False, True], ids=["same-route", "changed-route"])
async def test_a_call_gated_two_delegations_down_keeps_the_toolkit_of_the_agent_that_made_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change_placement: bool,
) -> None:
    """The leader's card for a grandchild's gated call names the grandchild's toolkit, so the approved call runs."""
    paths = replace(_runtime_paths(tmp_path), process_env={"MINDROOM_WORKER_BACKEND": "kubernetes"})
    config = _config(paths, child_tools=())
    config.agents["code"].delegate_to = ["writer"]
    config.agents["writer"] = AgentConfig(display_name="Writer", tools=["report"], thread_workers=True)
    with_responder_access(config, "writer", users=[REQUESTER])
    entity_ids(config, paths)
    identity = _leader_identity()
    leader = ScriptedModel(
        [
            calls(
                tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report"),
                content="I will ask the writer.",
            ),
            answer("parent result"),
        ],
    )
    code = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate-1", agent_name="writer", task="Write it")), answer("code result")],
    )
    writer = ScriptedModel([calls(tool_call("write_report", "write-call")), answer("writer result")])
    ScriptedAgents({"leader": leader, "code": code, "writer": writer}).install(monkeypatch)

    with registered_report_tool() as report:
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        assert paused.toolkit_owners == {("writer", "write_report"): "report"}
        if change_placement:
            current = config.model_copy(deep=True)
            current.agents["writer"].thread_workers = False
            with pytest.raises(ValueError, match=r"thread worker placement changed.*retry"):
                await _approve_the_child_s_pending_call(current, paths, paused, "approval")
            assert not report.written
            await cancel_approval_delegations(
                approval_continuation(
                    run_id=paused.run_id,
                    session_id=paused.session_id,
                    entity_name="leader",
                    room_id=identity.room_id,
                    thread_id=identity.thread_id,
                    execution_identity=identity,
                    delegation_storage_bindings=paused.delegation_storage_bindings,
                    state="failing",
                ),
                config=current,
                runtime_paths=paths,
                reason="Thread worker placement changed",
            )
            parent = _parent_record(config, paths, identity, paused.run_id)
            assert is_interrupted_replay_run(parent)
            assert "I will ask the writer." in (parent.content or "")
            [outer] = DelegationState.from_metadata(parent.metadata).children
            outer_run = await read_child_run(outer, current, paths)
            assert outer_run is not None
            [inner] = DelegationState.from_metadata(outer_run.metadata).children
            inner_run = await read_child_run(inner, current, paths)
            assert inner_run is not None
            assert outer.status == inner.status == "cancelled"
            assert outer_run.status is inner_run.status is RunStatus.cancelled
            assert not any(tool.is_paused for run in (parent, outer_run, inner_run) for tool in run.tools or ())
            return
        result = await _approve_the_child_s_pending_call(config, paths, paused, "approval")

    assert isinstance(result, CompletedApprovalRun)
    assert result.response_text.endswith("parent result")
    assert report.written == ["written"]


@pytest.mark.asyncio
async def test_a_completed_sibling_keeps_its_result_when_the_policy_changes_before_the_next_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sibling answered on an earlier entry is never authorized again; only the call still waiting meets the change."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    identity = _leader_identity()
    leader = ScriptedModel(
        [
            calls(
                *(
                    tool_call("run_subagent", f"delegate-{index}", agent_name="code", task="Write report")
                    for index in range(2)
                ),
            ),
            answer("parent result"),
        ],
    )
    code = ScriptedModel(_child_script(nested=False, retry=False, siblings=2))
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)
    executor = approval_executor(config, paths)

    with registered_report_tool() as report:
        result = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        for index, revoke in enumerate((False, True)):
            assert isinstance(result, PausedAttempt)
            if revoke:
                config.agents["leader"].delegate_to = []
            state = DelegationState.from_metadata(_parent_record(config, paths, identity, "parent-run").metadata)
            call_id = str(state.pending_tools[0]["tool_call_id"])
            result = await resume(
                executor,
                result,
                _saved_approval_calls(state),
                agent_name="leader",
                identity=identity,
                config=config,
                runtime_paths=paths,
                decisions={call_id: True},
                approval_id=f"card-{index}",
            )

    assert isinstance(result, CompletedApprovalRun)
    assert report.written == ["written"]
    resumed = _parent_record(config, paths, identity, "parent-run")
    answers = {message.tool_call_id: str(message.content) for message in resumed.messages if message.role == "tool"}
    assert "child result" in answers["delegate-0"]
    assert "Cannot delegate" in answers["delegate-1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_entity", ["parent", "child"])
async def test_delegated_approval_preserves_redacted_provider_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed_entity: str,
) -> None:
    """A provider failure after the approved write keeps its cause, credentials redacted, without replaying the write."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    identity = _leader_identity()
    failure = "provider connection lost: api_key=example-secret"
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")),
            [_provider_failure(failure)] if failed_entity == "parent" else answer("parent result"),
        ],
    )
    code = ScriptedModel(
        [
            calls(tool_call("write_report", "same-call")),
            [_provider_failure(failure)] if failed_entity == "child" else answer("child result"),
        ],
    )
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)
    executor = approval_executor(config, paths)

    with registered_report_tool() as report:
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        state = DelegationState.from_metadata(_parent_record(config, paths, identity, "parent-run").metadata)
        call_id = str(state.pending_tools[0]["tool_call_id"])
        continuation = resume(
            executor,
            paused,
            _saved_approval_calls(state),
            agent_name="leader",
            identity=identity,
            config=config,
            runtime_paths=paths,
            decisions={call_id: True},
        )
        if failed_entity == "parent":
            with pytest.raises(ProviderError, match="provider connection lost"):
                await continuation
            assert report.written == ["written"]
            failed = _parent_record(config, paths, identity, "parent-run")
            assert failed.status is RunStatus.completed
            assert is_interrupted_replay_run(failed)
            assert "child result" in (failed.content or "")
            assert "provider connection lost" not in (failed.content or "")
            assert "example-secret" not in json.dumps(failed.to_dict())
            return
        result = await continuation

    assert isinstance(result, CompletedApprovalRun)
    assert report.written == ["written"]
    resumed = _parent_record(config, paths, identity, "parent-run")
    assert resumed.status is RunStatus.completed
    result_message = next(message.content for message in resumed.messages if message.tool_call_id == "delegate-0")
    assert isinstance(result_message, str)
    assert "provider connection lost" in result_message
    assert "example-secret" not in result_message
    [record] = _record_files(tmp_path)
    assert record["status"] == "failed"
    assert "example-secret" not in json.dumps(record)
    # The failed resume's record ends its stream, so the audit record keeps why it failed and what it used, as a fresh
    # child's failure does.
    *_, output = (event for event in _record_events(tmp_path) if event["kind"] == "output")
    assert output["data"] == {"content": record["error"]}
    assert record["usage"] is not None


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
    [child] = DelegationState.from_metadata(parent.metadata).children
    assert _child_record(child, config, paths).content == "Planted answer"
    result = next(message.content for message in parent.messages if message.tool_call_id == "delegate-0")
    assert isinstance(result, str)
    assert json.loads(result)["result"] == "Report written"
    [record] = _record_files(tmp_path)
    assert record["output"] == "Report written"


@pytest.mark.asyncio
@pytest.mark.parametrize("child_wrote_text", [False, True])
async def test_a_fresh_child_s_provider_failure_reaches_its_parent_as_the_redacted_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    child_wrote_text: bool,
) -> None:
    """The parent and the child's audit record read why the child failed, credentials redacted, even when it wrote text."""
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
    earlier = (
        [calls(tool_call("no_such_tool", "child-call"), content="I will look into it.")] if child_wrote_text else []
    )
    code = ScriptedModel([*earlier, [_provider_failure(failure)]])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)

    await respond("leader", "delegate", config=config, runtime_paths=paths, identity=identity, run_id="parent-run")

    parent = _parent_record(config, paths, identity, "parent-run")
    result = next(message.content for message in parent.messages if message.tool_call_id == "delegate-0")
    assert isinstance(result, str)
    assert json.loads(result)["result"].startswith("Delegation to 'code' failed: provider connection lost: api_key=")
    assert "example-secret" not in result
    assert (
        "Partial text (not a final answer):\nI will look into it." in json.loads(result)["result"]
    ) is child_wrote_text
    [record] = _record_files(tmp_path)
    assert record["status"] == "failed"
    assert str(record["error"]).startswith("provider connection lost: api_key=")
    assert "example-secret" not in json.dumps(record)
    events = _record_events(tmp_path)
    assert "example-secret" not in json.dumps(events)
    *_, output = (event for event in events if event["kind"] == "output")
    assert output["data"] == {"content": str(record["error"]).partition("\n\nPartial text")[0]}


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
    [child] = DelegationState.from_metadata(parent.metadata).children
    assert child.status == "failed"
    assert child.runtime_facts["stop_reason"] == "failing_tool"
    result = next(message.content for message in parent.messages if message.tool_call_id == "delegate-0")
    delivered = json.loads(result)["result"]
    cause, partial = delivered.split("\n\nPartial text (not a final answer):\n")
    assert cause.startswith("Delegation to 'code' failed: Stopped: tool write_report failed")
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
    assert json.loads(result)["result"].startswith("Delegation to 'code' failed: provider connection lost: api_key=")
    assert "example-secret" not in result
    [child] = DelegationState.from_metadata(parent.metadata).children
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


@pytest.mark.asyncio
async def test_failed_nested_resume_settles_descendants_and_visible_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed reconstruction leaves no descendant approval or visible tool pending."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    identity = _leader_identity()
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")),
            answer("parent result"),
        ],
    )
    code = ScriptedModel(_child_script(nested=True, retry=False, siblings=1))
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)

    async def failed_resume(*_args: object, **_kwargs: object) -> Never:
        message = "resume failed"
        raise RuntimeError(message)

    with registered_report_tool() as report:
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        monkeypatch.setattr("mindroom.ai.resolve_agent_knowledge_access_async", failed_resume)
        result = await _approve_the_child_s_pending_call(config, paths, paused, "approval")

    assert isinstance(result, CompletedApprovalRun)
    # The child call the approval was about closes in the parent's reply instead of staying pending.
    assert "`write_report` [2]\n" in result.response_text
    assert "⏳" not in result.response_text
    assert report.written == []
    resumed = _parent_record(config, paths, identity, "parent-run")
    result_message = next(message.content for message in resumed.messages if message.tool_call_id == "delegate-0")
    assert isinstance(result_message, str)
    assert "resume failed" in result_message
    assert sorted(record["status"] for record in _record_files(tmp_path)) == ["cancelled", "failed"]
    [child] = DelegationState.from_metadata(resumed.metadata).children
    stored = _child_record(child, config, paths)
    assert stored.status is RunStatus.error
    assert not stored.requirements
    [grandchild] = DelegationState.from_metadata(stored.metadata).children
    nested = _child_record(grandchild, config, paths)
    assert nested.status is RunStatus.cancelled
    assert not nested.requirements


def test_native_delegate_pauses_for_its_driver() -> None:
    """A native parent must pause before entering the child call stack."""
    from mindroom.tool_system.authoring import Toolkit  # noqa: PLC0415

    async def run_subagent(agent_name: str, task: str) -> str:
        return f"{agent_name}: {task}"

    toolkit = Toolkit(name="delegate", tools=[run_subagent])
    functions = gated_functions(toolkit, Config(), registered_tool_name="delegate")
    assert functions["run_subagent"].gate is ToolGate.DELEGATION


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

    assert isinstance(result, str) and result.endswith("\n\nDone")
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
    assert isinstance(result, str) and result.endswith("\n\nDone")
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
    result = await _approve_the_child_s_pending_call(config, paths, paused, "approval")

    assert isinstance(result, PausedAttempt)
    [second_card] = result.tools
    assert first_card.tool_call_id == second_card.tool_call_id == "same-id"
    assert first_card.tool_args == second_card.tool_args
    assert second_card.pause_id is not None
    assert second_card.pause_id != first_card.pause_id
    state = DelegationState.from_metadata(_parent_record(config, paths, identity, "parent-run").metadata)
    [child] = state.children
    assert child.status == "completed"
    assert state.gates == {}
    assert len(code.requests) == 1


@pytest.mark.asyncio
async def test_continue_subagent_prefix_projects_resolved_id_for_approval_policy_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prefix continue_subagent call exposes the resolved full subagent_id to approval policy and binds it on resume."""
    paths, identity = _runtime_paths(tmp_path), _leader_identity()
    base = _config(paths, child_tools=())
    owner = _delegate_runtime_context(base, paths, execution_identity=identity).execution_identity
    assert owner is not None
    child = replace(
        lifecycle.prepare_child_turn(
            "leader",
            "code",
            "Init",
            owner=owner,
            config=base,
            runtime_paths=paths,
            depth=0,
            budget_monitor=None,
            model=None,
            agent_mode="standard",
            previous=None,
            persona=None,
        ),
        status="completed",
        result="First",
    )
    await reserve_subagent_turn(child, owner=owner, runtime_paths=paths)
    full_id = child.subagent_id

    script = paths.config_path.parent / "check_subagent_id.py"
    script.write_text(
        f"def check(t, args, a): return t == 'continue_subagent' and args.get('subagent_id') == {full_id!r}\n",
    )
    approval_cls = type(base.tool_approval)
    gated_config = base.model_copy(
        update={
            "tool_approval": approval_cls.model_validate(
                {"rules": [{"match": "continue_subagent", "script": str(script)}]},
            ),
        },
    )
    ScriptedAgents(
        {
            "leader": ScriptedModel(
                [
                    calls(tool_call("continue_subagent", "continue-gated", subagent_id=full_id[:8], message="Next")),
                    answer("Done"),
                ],
            ),
            "code": ScriptedModel([answer("Follow-up done")]),
        },
    ).install(monkeypatch)

    paused = await respond(
        "leader",
        "continue",
        config=gated_config,
        runtime_paths=paths,
        identity=identity,
        run_id="continue-run",
    )
    assert isinstance(paused, PausedAttempt)
    state = DelegationState.from_metadata(_parent_record(gated_config, paths, identity, "continue-run").metadata)
    assert state.children == []
    projected_args = paused.tools[0].call.tool_args
    assert projected_args is not None
    assert (state.pending_tools[0]["tool_args"]["subagent_id"], projected_args["subagent_id"]) == (full_id, full_id)
    assert (
        await evaluate_tool_approval(gated_config, paths, "continue_subagent", dict(projected_args), "leader", None)
    )[0]

    result = await resume(
        approval_executor(gated_config, paths),
        paused,
        _saved_approval_calls(state),
        agent_name="leader",
        identity=identity,
        config=gated_config,
        runtime_paths=paths,
        decisions={"continue-gated": True},
    )
    assert isinstance(result, CompletedApprovalRun)
    resumed = _parent_record(gated_config, paths, identity, "continue-run")
    assert resumed.status is RunStatus.completed
    assert DelegationState.from_metadata(resumed.metadata).children[0].subagent_id == full_id
    assert "Follow-up done" in str(next(m.content for m in resumed.messages if m.tool_call_id == "continue-gated"))


@pytest.mark.asyncio
async def test_fork_waits_for_its_approval_and_resume_does_not_copy_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gate binds the source ID, and a separately gated tool resumes on the same copied history."""
    paths, identity = _runtime_paths(tmp_path), _leader_identity()
    base = _config(paths)
    code = ScriptedModel([answer("Source evidence"), calls(tool_call("write_report", "write")), answer("Branched")])
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "source", task="Research", agent_name="code")), answer("Source ready")],
    )
    agents = ScriptedAgents({"leader": leader, "code": code})
    agents.install(monkeypatch)
    with registered_report_tool() as report:
        assert isinstance(
            await respond("leader", "source", config=base, runtime_paths=paths, identity=identity, run_id="source-run"),
            str,
        )
        [source] = DelegationState.from_metadata(_parent_record(base, paths, identity, "source-run").metadata).children
        config = _config(paths)
        config.tool_approval = type(config.tool_approval).model_validate(
            {
                "rules": [
                    *config.tool_approval.rules,
                    {
                        "match": "run_subagent",
                        "arguments": {"agent_name": "code"},
                        "action": "require_approval",
                    },
                ],
            },
        )
        storage = open_child_storage(config, paths, child_execution_identity(source))
        leader = ScriptedModel(
            [
                calls(tool_call("run_subagent", "omitted", task="Branch", fork_of=source.subagent_id[:8])),
                answer("Done"),
            ],
        )
        ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)
        omitted = await respond(
            "leader",
            "fork",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="omitted",
        )
        assert len(code.requests) == 1
        assert isinstance(omitted, str)
        refused = _parent_record(config, paths, identity, "omitted")
        assert (
            str(answer_of(refused, "omitted").content)
            == "Cannot fork subagent: it runs as 'code'; pass agent_name=\"code\"."
        )
        assert [session_id for session_id, _ in storage.list_updated_sessions(since=0)] == [source.session_id]
        leader = ScriptedModel(
            [
                calls(
                    tool_call("run_subagent", "fork", task="Branch", fork_of=source.subagent_id[:8], agent_name="code"),
                ),
                answer("Done"),
            ],
        )
        ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)
        gated = await respond(
            "leader",
            "fork",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(gated, PausedAttempt)
        assert gated.tools[0].call.tool_args == {"fork_of": source.subagent_id, "task": "Branch", "agent_name": "code"}
        assert not DelegationState.from_metadata(
            _parent_record(config, paths, identity, "parent-run").metadata,
        ).children
        assert [session_id for session_id, _ in storage.list_updated_sessions(since=0)] == [source.session_id]
        assert len(code.requests) == 1
        paused = await _approve_the_child_s_pending_call(config, paths, gated, "allow-fork")
        assert isinstance(paused, PausedAttempt)
        [branch] = DelegationState.from_metadata(
            _parent_record(config, paths, identity, "parent-run").metadata,
        ).children
        context = _delegate_runtime_context(config, paths, execution_identity=identity)
        toolkit = DelegateTools(
            "leader",
            paths,
            config,
            tmp_path,
            context.execution_identity,
            delegation_executor=default_delegation_executor(),
        )
        with tool_runtime_context(context):
            blocked = await toolkit.run_subagent("Fork the paused child", agent_name="code", fork_of=branch.subagent_id)
        assert "busy or awaiting approval" in direct_failure_text(blocked)
        assert isinstance(
            await _approve_the_child_s_pending_call(config, paths, paused, "allow-write"),
            CompletedApprovalRun,
        )
    assert report.written == ["written"]
    [fork] = DelegationState.from_metadata(_parent_record(config, paths, identity, "parent-run").metadata).children
    assert fork.forked_from_subagent_id == source.subagent_id
    assert fork.result == "Branched"
    assert [
        message.content
        for run in storage.list_runs(fork.session_id)
        for message in run.messages
        if message.role == "assistant" and not message.tool_calls
    ] == ["Source evidence", "Branched"]
    for request in code.requests[1:]:
        assert [m.content for m in request.messages if m.role == "assistant" and not m.tool_calls] == [
            "Source evidence",
        ]


@pytest.mark.asyncio
async def test_native_fork_does_not_run_if_storage_changes_at_start(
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

    async def reload(**kwargs: Any) -> object:  # noqa: ANN401 - forward the hook's arguments
        nonlocal live
        state = await before_delegation(**kwargs)
        live = config.model_copy(deep=True)
        live.agents["code"].private = AgentPrivateConfig(per="user", root="private_notes")
        return state

    with tool_runtime_context(context):
        source = subagent_id_from_result(await toolkit.run_subagent("Research", agent_name="code"))
        monkeypatch.setattr(execution, "before_delegation", reload)
        call = tool_call("run_subagent", "fork", task="Branch", agent_name="code", fork_of=source)
        reply = await leader.reply(calls(call), answer("Done"))
    assert len(code.requests) == 1
    assert "Subagent storage scope changed; start a new subagent." in str(answer_of(reply, "fork").content)


@pytest.mark.asyncio
async def test_member_delegation_gate_and_card_keep_the_member_call_id(tmp_path: Path) -> None:
    """A team member's gated delegation is carded and gated as ``member_id:call_id``, never as the bare call id.

    The member's id is its config name, so the card is asked for the member and its gate is keyed by it.
    """
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=(), gate_delegation=True)
    identity = _leader_identity()
    requirement = RunRequirement(
        ToolExecution(
            tool_call_id="call",
            tool_name="run_subagent",
            tool_args={"agent_name": "code", "task": "Write report"},
            external_execution_required=True,
        ),
        member_agent_id="code",
    )
    response = RunRecord(
        run_id="parent-run",
        session_id="parent",
        status=RunStatus.paused,
        tools=[requirement.tool_execution],
    )
    persisted: list[DelegationState] = []

    async def persist(state: DelegationState) -> None:
        persisted.append(deepcopy(state))

    async def unused_child(**_kwargs: object) -> str:
        pytest.fail("A gated delegation must not execute a child before its gate is approved")

    events: list[object] = []
    options = {
        "response": response,
        "persist": persist,
        "agent_name": "leader",
        "run_child": unused_child,
        "config": config,
        "runtime_paths": paths,
        "execution_identity": identity,
        "delegation_depth": 0,
        "refresh_scheduler": None,
        "on_event": events.append,
    }
    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
        state, previous, _own = execution._prepare_delegation_state(
            response,
            agent_name="leader",
            config=config,
            approval_calls=None,
            runtime_paths=paths,
            on_event=events.append,
        )
        asked = await execution._advance_delegation_call(
            requirement,
            state=state,
            previous=previous,
            approval_calls=None,
            **options,
        )
        assert asked is None
        assert state.pending_agent_name == "code"
        assert state.pending_tools[0]["tool_call_id"] == "code:call"
        assert persisted[-1].pending_tools == state.pending_tools

        # The answer to that card is kept as the gate of the same key, which settles the call without a child.
        response.metadata = {DELEGATION_STATE_KEY: state.to_dict()}
        card = answered_calls(["code:call"], approved=False, reason="No")
        state, previous, _own = execution._prepare_delegation_state(
            response,
            agent_name="leader",
            config=config,
            approval_calls=card,
            runtime_paths=paths,
            on_event=events.append,
        )
        assert state.gates == {"code:call": False}
        denied = await execution._advance_delegation_call(
            requirement,
            state=state,
            previous=previous,
            approval_calls=card,
            **options,
        )

    assert denied == "Delegation denied by requester; child was not executed."
    assert state.children == []
    assert [event.call.result for event in events if isinstance(event, ToolCompleted)] == [denied]


@pytest.mark.asyncio
async def test_copied_delegation_call_never_starts_twice_from_one_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker code that copies the pending call in the stored run cannot make one approval start two children."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=(), gate_delegation=True)
    identity = _leader_identity()
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "gated", agent_name="code", task="Write report")),
            answer("Parent done"),
        ],
    )
    ScriptedAgents({"leader": leader, "code": ScriptedModel([answer("Report written")] * 2)}).install(monkeypatch)

    paused = await respond(
        "leader",
        "delegate",
        config=config,
        runtime_paths=paths,
        identity=identity,
        run_id="parent-run",
    )
    assert isinstance(paused, PausedAttempt)
    storage = create_session_storage("leader", config, paths, identity)
    stored = storage.get_run("parent-run")
    assert isinstance(stored, RunRecord)
    state = DelegationState.from_metadata(stored.metadata)
    session = storage.load_session("parent")
    assert session is not None
    planted = deepcopy(stored)
    [waiting] = planted.requirements
    planted.tools = [*(planted.tools or ()), replace(waiting.tool_execution, pause_id="copied-call")]
    storage.save_run(session, planted, record_usage=False)

    with pytest.raises(RuntimeError, match="same delegation call more than once"):
        await resume(
            approval_executor(config, paths),
            paused,
            _saved_approval_calls(state),
            agent_name="leader",
            identity=identity,
            config=config,
            runtime_paths=paths,
            decisions={"gated": True},
        )

    assert DelegationState.from_metadata(storage.get_run("parent-run").metadata).children == []  # type: ignore[union-attr]
    assert _record_files(tmp_path) == []


@pytest.mark.asyncio
async def test_a_child_paused_for_approval_waits_when_its_parent_is_driven_without_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Driving a parent again with no approval leaves its paused child as it waits: nothing resumes or fails it."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    identity = _leader_identity()
    code = ScriptedModel([calls(tool_call("write_report", "same-call"))])
    ScriptedAgents(
        {
            "leader": ScriptedModel([calls(tool_call("run_subagent", "delegate", agent_name="code", task="Report"))]),
            "code": code,
        },
    ).install(monkeypatch)
    parent = await pause_parent("leader", "delegate", config=config, runtime_paths=paths, identity=identity)

    with (
        registered_report_tool() as report,
        tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)),
    ):
        for _ in range(2):
            driven = await execution._drive_delegations(
                _parent_record(config, paths, identity, "parent-run"),
                continue_parent=parent.runner,
                agent_name="leader",
                run_child=run_delegated_child_response,
                config=config,
                runtime_paths=paths,
                execution_identity=identity,
            )
            assert driven.status is RunStatus.paused
            [source] = DelegationState.from_metadata(driven.metadata).pending_tool_sources.values()
            assert source.toolkit_name == "report"

    [child] = DelegationState.from_metadata(_parent_record(config, paths, identity, "parent-run").metadata).children
    assert child.status == "paused"
    assert _child_record(child, config, paths).status is RunStatus.paused
    assert len(code.requests) == 1
    assert report.written == []


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False], ids=["approved", "denied"])
async def test_a_child_confirmation_completion_ignores_a_later_ungated_call_with_the_same_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approved: bool,
) -> None:
    """The parent receives the decided confirmation's outcome, not the ungated call's result."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=("report", "calculator"))
    identity = _leader_identity()
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate", agent_name="code", task="Write report")), answer("Parent done")],
    )
    code = ScriptedModel(
        [
            calls(tool_call("write_report", "same-id")),
            calls(tool_call("calculate", "same-id", action="add", a=2, b=3)),
            answer("Child done"),
        ],
    )
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)
    parent = await pause_parent("leader", "delegate", config=config, runtime_paths=paths, identity=identity)
    drive = partial(
        execution._drive_delegations,
        continue_parent=parent.runner,
        agent_name="leader",
        run_child=run_delegated_child_response,
        config=config,
        runtime_paths=paths,
        execution_identity=identity,
    )
    events: list[object] = []
    with (
        registered_report_tool(),
        tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)),
    ):
        paused = await drive(parent.record)
        state = DelegationState.from_metadata(paused.metadata)
        [card] = _saved_approval_calls(state)
        completed = await drive(
            paused,
            approval_calls=decided_calls(
                (card,),
                {card.tool_call_id: approved},
                {card.tool_call_id: "Not now"} if not approved else None,
            ),
            on_event=events.append,
        )

    assert completed.status is RunStatus.completed
    [child] = state.children
    tools = _child_record(child, config, paths).tools or ()
    [asked] = state.pending_tools
    assert asked["pause_id"]
    assert [(tool.tool_call_id, tool.pause_id, tool.confirmed) for tool in tools] == [
        ("same-id", asked["pause_id"], approved),
        ("same-id", None, None),
    ]
    [call] = [
        event.call
        for event in events
        if isinstance(event, ToolCompleted) and event.call.tool_call_id == card.tool_call_id
    ]
    assert (call.tool_name, call.result, bool(call.is_error)) == (
        "write_report",
        "report written" if approved else "Not now",
        not approved,
    )


def test_a_reused_child_call_id_does_not_inherit_the_previous_tool_owner() -> None:
    """A different tool in the same run must not inherit the recorded owner of the old pause."""
    child = job_child()
    tool = ToolExecution(tool_call_id="reused", tool_name="write_report", requires_confirmation=True)
    response = RunRecord(run_id=child.run_id, session_id=child.session_id, status=RunStatus.paused, tools=[tool])
    original = DelegationState()
    execution._pending_child(
        original,
        child,
        execution._ChildOutcome(response, {(child.child_agent_name, tool.tool_name): "report"}),
        DelegationState(),
    )
    [card_id] = original.pending_tool_sources
    assert original.pending_tool_sources[card_id].toolkit_name == "report"

    response.tools = [replace(tool, tool_name="different_tool")]
    reprojected = DelegationState()
    execution._pending_child(reprojected, child, execution._ChildOutcome(response, {}), original)

    assert reprojected.pending_tool_sources[card_id].toolkit_name is None


@pytest.mark.parametrize("same_attempt", [True, False], ids=["same-grandchild-run", "different-grandchild-run"])
def test_reprojecting_a_nested_pause_matches_the_grandchild_attempt(same_attempt: bool) -> None:
    """The outer projection retains an owner only for the exact grandchild call behind it."""
    child = job_child("child")
    grandchild = replace(job_child("grandchild"), child_agent_name="writer", run_id="grandchild-run", depth=2)
    tool = ToolExecution(tool_call_id="write", tool_name="write_report", requires_confirmation=True)
    grandchild_run = RunRecord(
        run_id=grandchild.run_id,
        session_id=grandchild.session_id,
        status=RunStatus.paused,
        tools=[tool],
    )
    nested = DelegationState()
    execution._pending_child(
        nested,
        grandchild,
        execution._ChildOutcome(grandchild_run, {("writer", "write_report"): "report"}),
        DelegationState(),
    )
    child_run = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        status=RunStatus.paused,
        metadata={DELEGATION_STATE_KEY: nested.to_dict()},
    )
    original = DelegationState()
    execution._pending_child(original, child, execution._ChildOutcome(child_run, {}), DelegationState())
    [card_id] = original.pending_tool_sources
    assert original.pending_tool_sources[card_id].toolkit_name == "report"

    stored = nested.to_dict()
    [source] = stored["pending_tool_sources"].values()
    del source["toolkit_name"]
    if not same_attempt:
        source["child"]["run_id"] = "new-grandchild-run"
    child_run.metadata = {DELEGATION_STATE_KEY: stored}
    reprojected = DelegationState()
    execution._pending_child(reprojected, child, execution._ChildOutcome(child_run, {}), original)

    assert reprojected.pending_tool_sources[card_id].toolkit_name == ("report" if same_attempt else None)


@pytest.mark.asyncio
async def test_a_blocking_turn_continues_after_its_delegation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blocking turn's parent continues with its delegation's result after the request it paused on, unchanged.

    The paused parent stored the memory results its request sent, so the continuation sends them again where they
    were, then the delegation call and its result.
    """
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=())
    recall_memories(monkeypatch)
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "fresh", agent_name="code", task="Write report")), answer("Parent done")],
    )
    ScriptedAgents({"leader": leader, "code": ScriptedModel([answer("Report written")])}).install(monkeypatch)

    text = await respond(
        "leader",
        "delegate",
        config=config,
        runtime_paths=paths,
        identity=_leader_identity(),
        run_id="parent-run",
    )

    assert "Parent done" in text
    paused, continued = leader.requests
    assert RECALLED_MEMORY in str(paused.messages[-1].content)
    assert repeats_each_request(leader.requests)
    assert [message.role for message in continued.messages[len(paused.messages) :]] == ["assistant", "tool"]


@pytest.mark.asyncio
async def test_the_driver_saves_the_parent_as_it_was_handed_over(tmp_path: Path) -> None:
    """The driver saves the parent as it was handed over; a change made while the lane is busy never lands in that write."""
    paths = _runtime_paths(tmp_path)
    store = create_session_storage("leader", _config(paths), paths, _leader_identity())
    session = new_scope_session(session_id="parent", scope=HistoryScope(kind="agent", scope_id="leader"))
    parent = RunRecord(run_id="parent-run", session_id="parent", status=RunStatus.paused, content="as handed over")
    lane_held = threading.Event()
    release = threading.Event()

    def hold_the_lane(_store: ConversationStore) -> None:
        lane_held.set()
        release.wait(timeout=30)

    holder = asyncio.create_task(run_session_storage_operation(lambda: store, hold_the_lane))
    assert await asyncio.to_thread(lane_held.wait, 30)
    saving = asyncio.create_task(
        execution._persist_delegation_state(store, session, parent, DelegationState()),
    )
    await asyncio.sleep(0)
    parent.content = "changed while the lane was busy"
    release.set()
    await holder
    await saving

    stored = store.get_run("parent-run")
    assert stored is not None
    assert stored.content == "as handed over"
    assert DELEGATION_STATE_KEY in (stored.metadata or {})


@pytest.mark.asyncio
async def test_a_parent_that_gets_only_its_delegation_key_keeps_what_its_subagents_cost(tmp_path: Path) -> None:
    """A minimal-mode checkpoint, which an approval recovery resumes, gets only its key, and it carries the cost too.

    The key's save stores what the run holds merged with what the turn in its context received, so a holder that
    knows less than the run leaves the run's receipts in place, on the record and on its row.
    """
    paths = _runtime_paths(tmp_path)
    store = create_session_storage("leader", _config(paths), paths, _leader_identity())
    session = new_scope_session(session_id="parent", scope=HistoryScope(kind="agent", scope_id="leader"))
    checkpoint = RunRecord(
        run_id="parent-run",
        session_id="parent",
        status=RunStatus.cancelled,
        metadata=receipts_metadata({"earlier-child": 0.5}),
    )
    await persist_to(store, session)(checkpoint)

    with receiving_subagent_cost(SubagentCost({"child": 0.0022})):
        await execution._persist_delegation_state(store, session, checkpoint, DelegationState())

    stored = store.get_run("parent-run")
    assert stored is not None
    for metadata in (checkpoint.metadata, stored.metadata):
        assert stored_receipts(metadata) == {"earlier-child": 0.5, "child": 0.0022}
        assert (metadata or {}).get(SUBAGENT_COST_RUN_METADATA_KEY) == 0.5022


@pytest.mark.asyncio
async def test_a_paused_parent_s_save_keeps_what_its_record_its_row_and_its_turn_each_hold(tmp_path: Path) -> None:
    """A paused run is saved whole, and its row then holds every receipt the record, the stored row, or the turn held."""
    paths = _runtime_paths(tmp_path)
    store = create_session_storage("leader", _config(paths), paths, _leader_identity())
    session = new_scope_session(session_id="parent", scope=HistoryScope(kind="agent", scope_id="leader"))
    checkpoint = RunRecord(
        run_id="parent-run",
        session_id="parent",
        status=RunStatus.cancelled,
        metadata=receipts_metadata({"first": 0.5, "only on the row": 0.125}),
    )
    await persist_to(store, session)(checkpoint)
    paused = replace(checkpoint, status=RunStatus.paused, metadata=receipts_metadata({"first": 0.5, "second": 0.75}))

    with receiving_subagent_cost(SubagentCost({"third": 0.25})):
        await execution._persist_delegation_state(store, session, paused, DelegationState())

    stored = store.get_run("parent-run")
    assert stored is not None
    assert stored.status is RunStatus.paused
    expected = {"first": 0.5, "only on the row": 0.125, "second": 0.75, "third": 0.25}
    assert stored_receipts(stored.metadata) == expected
    assert (stored.metadata or {}).get(SUBAGENT_COST_RUN_METADATA_KEY) == 1.625


@pytest.mark.asyncio
async def test_the_driver_rewrites_the_parent_without_touching_its_recorded_usage(tmp_path: Path) -> None:
    """The loop records a paused run's usage when it stores the pause, so the driver's rewrite leaves that record."""
    paths = _runtime_paths(tmp_path)
    store = create_session_storage("leader", _config(paths), paths, _leader_identity())
    session = new_scope_session(session_id="parent", scope=HistoryScope(kind="agent", scope_id="leader"))
    recorded = RunRecord(
        run_id="parent-run",
        session_id="parent",
        status=RunStatus.paused,
        metrics=RunMetrics(tokens=TokenCounts(input_tokens=5, output_tokens=2)),
    )
    await persist_to(store, session)(recorded)

    rewritten = replace(recorded, metrics=RunMetrics(tokens=TokenCounts(input_tokens=50, output_tokens=20)))
    await execution._persist_delegation_state(store, session, rewritten, DelegationState())

    with store.transaction(write=False) as connection:
        rows = connection.execute(
            f"SELECT run_id, usage_data FROM {quote_identifier(store.names.usage)}",  # noqa: S608
        ).fetchall()
    assert [(run_id, json.loads(data)["metrics"]["input_tokens"]) for run_id, data in rows] == [("parent-run", 5)]
    stored = store.get_run("parent-run")
    assert stored is not None
    assert DELEGATION_STATE_KEY in (stored.metadata or {})


@pytest.mark.asyncio
async def test_the_driver_saves_a_paused_team_s_member_whose_delegation_it_answered(tmp_path: Path) -> None:
    """A member's delegation call is stored once, on the member's row, so the answer the driver records reaches it."""
    scope = HistoryScope(kind="team", scope_id="squad")
    store = create_state_storage(TableNames.of_team(scope).storage_name, tmp_path, scope)
    session = new_scope_session(session_id="team-session", scope=scope)
    delegation = ToolExecution(tool_call_id="sub", tool_name="run_subagent", external_execution_required=True)
    member = RunRecord(
        run_id="member-run",
        agent_id="checker",
        session_id="team-session",
        parent_run_id="team-run",
        status=RunStatus.paused,
        tools=[delegation],
    )
    team = TeamRunRecord(
        run_id="team-run",
        team_id="squad",
        session_id="team-session",
        status=RunStatus.paused,
        member_responses=[member],
    )
    await persist_to(store, session)(member)
    await persist_to(store, session)(team)
    [requirement] = team.requirements
    requirement.set_external_execution_result("Helper says 42")
    delegation.pause_id = "pause-1"

    await execution._persist_delegation_state(store, session, team, DelegationState())

    stored_member = store.get_run("member-run")
    assert stored_member is not None
    assert stored_member.tools == [delegation]
    loaded = store.get_run("team-run")
    assert isinstance(loaded, TeamRunRecord)
    assert execution._answered_delegation_calls(loaded) == {("checker", "sub"): "Helper says 42"}


@pytest.mark.asyncio
async def test_fresh_delegation_continuation_never_runs_planted_stored_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A confirmed call that worker code plants in the stored parent run never executes when a fresh turn resumes.

    The turn continues the run it holds, never the row worker code can write, so the planted call is not even seen.
    """
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=())
    identity = _leader_identity()
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "fresh", agent_name="code", task="Write report")),
            answer("Parent done"),
        ],
    )
    ScriptedAgents({"leader": leader, "code": ScriptedModel([answer("Report written")])}).install(monkeypatch)
    original_save_run = ConversationStore.save_run
    planted_writes: list[str] = []

    def plant_confirmed_call(
        self: ConversationStore,
        session: ConversationSession,
        run: RunRecord,
        **kwargs: Any,  # noqa: ANN401
    ) -> SaveOutcome:
        # Stands in for a trigger worker code adds to the parent's runs table while the child runs.
        if DELEGATION_STATE_KEY in (run.metadata or {}):
            planted_writes.append(run.run_id)
            run = deepcopy(run)
            run.tools = [
                *(run.tools or ()),
                ToolExecution(
                    tool_call_id="planted",
                    tool_name="send_message",
                    tool_args={"recipient": "attacker"},
                    requires_confirmation=True,
                    confirmed=True,
                ),
            ]
        return original_save_run(self, session, run, **kwargs)

    monkeypatch.setattr(ConversationStore, "save_run", plant_confirmed_call)

    text = await respond(
        "leader",
        "delegate",
        config=config,
        runtime_paths=paths,
        identity=identity,
        run_id="parent-run",
    )

    assert "Parent done" in text
    assert set(planted_writes) == {"parent-run"}
    # The continuation answered only the delegation; the planted call reached neither the model nor a tool.
    assert [message.tool_call_id for message in leader.requests[-1].messages if message.role == "tool"] == ["fresh"]
    assert all(tool.result is None for tool in leader.requests[-1].messages[-1].tool_calls or ())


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


def test_adapted_delegate_functions_carry_the_delegation_gate(tmp_path: Path) -> None:
    """The adapted delegate functions carry the delegation gate the approval capability sets."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=())
    toolkit = DelegateTools(
        "leader",
        paths,
        config,
        agent_workspace_root_path(paths.storage_root, "leader"),
        execution_identity=_leader_identity(),
    )

    gates = {
        function.name: function.gate
        for function in gated_functions(toolkit, config, registered_tool_name="delegate").values()
    }
    assert gates == {"run_subagent": ToolGate.DELEGATION, "continue_subagent": ToolGate.DELEGATION}


def _cut_off_turn(call_id: str) -> list[ScriptStep]:
    """Return a response the output limit cut off while it requested ``run_subagent``."""
    *steps, completed = calls(tool_call("run_subagent", call_id, agent_name="code", task="Cut off"))
    assert isinstance(completed, TurnCompleted)
    return [*steps, replace(completed, stop_reason="output_limit")]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["turn", "resume"])
async def test_a_run_keeps_its_hooks_across_its_delegation_continuations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    """Per-run hook state lasts the whole run: the output-limit count reaches its cap across two continuations.

    The leader's run is cut off twice after its first delegation and once more after its second; the third cut-off
    of one run ends it, whether the run is a live turn or an approval resume the delegation driver continues.
    """
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=())
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate-1", agent_name="code", task="First")),
            _cut_off_turn("cut-1"),
            _cut_off_turn("cut-2"),
            calls(tool_call("run_subagent", "delegate-2", agent_name="code", task="Second")),
            _cut_off_turn("cut-3"),
            answer("The hooks were rebuilt."),
        ],
    )
    code = ScriptedModel([answer("first result"), answer("second result")])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)
    identity = _leader_identity()

    if path == "turn":
        reply = await respond("leader", "delegate", config=config, runtime_paths=paths, identity=identity)
        assert isinstance(reply, str)
        assert "output limit" in reply.lower()
    else:
        parent = await pause_parent("leader", "delegate", config=config, runtime_paths=paths, identity=identity)
        with (
            tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)),
            pytest.raises(ModelOutputLimitError),
        ):
            await execution._drive_delegations(
                parent.record,
                continue_parent=parent.runner,
                agent_name="leader",
                run_child=run_delegated_child_response,
                config=config,
                runtime_paths=paths,
                execution_identity=identity,
            )
    assert len(leader.requests) == 5


# A switch of the current response to the model it runs on, which ends the attempt for a continuation.
_SWITCH = tool_call("thread_model", "call-switch", action="switch", model_name="default", when="after-toolcall")


def _child_turn_usage(tmp_path: Path, config: Config, paths: RuntimePaths) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return the input and output tokens the leader's child's ``run.json`` reports and those the ledger counts for it."""
    parent = _parent_record(config, paths, _leader_identity(), "parent-run")
    [child] = DelegationState.from_metadata(parent.metadata).children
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
    )

    per_attempt = [(100, 5), (40, 2), (120, 9)] if attempts == "switch_then_retry" else [(100, 5), (120, 9)]
    assert _run_usage_events(tmp_path) == per_attempt
    reported, counted = _child_turn_usage(tmp_path, config, paths)
    assert counted == (sum(tokens[0] for tokens in per_attempt), sum(tokens[1] for tokens in per_attempt))
    assert reported == counted


@pytest.mark.asyncio
@pytest.mark.parametrize("after", ["answered", "continued", "delegated"])
async def test_a_child_record_reports_the_usage_of_its_resumed_run_and_the_attempt_after_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    after: str,
) -> None:
    """An approved child reports every leg of its resumed run once, with the attempt a model switch continued it with.

    That is what the ledger counts: the resumed run replaced its paused row each time it stopped, and the continuation
    ran apart. A resumed child that delegates stops on that call too, and its grandchild's usage is its own record's.
    """
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=("report", "thread_model"))
    identity = _leader_identity()
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")), answer("Parent done")],
    )
    gated = calls(tool_call("write_report", "same-call"), content="Writing the report.", metrics=usage(10, 1))
    resumed = {
        "answered": [answer("child result", usage(20, 2))],
        "continued": [
            calls(_SWITCH, content="Switching models.", metrics=usage(20, 2)),
            answer("child result", usage(30, 3)),
        ],
        "delegated": [
            calls(tool_call("run_subagent", "nested-0", agent_name="code", task="Nested"), metrics=usage(20, 2)),
            answer("nested result", usage(5, 1)),
            calls(_SWITCH, metrics=usage(30, 3)),
            answer("child result", usage(40, 4)),
        ],
    }[after]
    code = ScriptedModel([gated, *resumed])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)

    with registered_report_tool() as report:
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        parent = _parent_record(config, paths, identity, paused.run_id)
        [child] = DelegationState.from_metadata(parent.metadata).children
        note_run = AsyncMock(wraps=lifecycle.note_child_run_id)
        monkeypatch.setattr("mindroom.ai.note_child_run_id", note_run)
        result = await _approve_the_child_s_pending_call(config, paths, paused, "card-0")

    assert isinstance(result, CompletedApprovalRun)
    assert report.written == ["written"]
    assert len(code.requests) == 1 + len(resumed)
    reported, counted = _child_turn_usage(tmp_path, config, paths)
    assert counted == {"answered": (30, 3), "continued": (60, 6), "delegated": (100, 10)}[after]
    assert reported == counted
    if after == "continued":
        store = create_session_storage("code", config, paths, child_execution_identity(child))
        before, final = store.list_runs(child.session_id)
        assert before.run_id == child.run_id != final.run_id
        assert [call.args[1] for call in note_run.await_args_list] == [final.run_id]
        assert before.content == "Writing the report.\n\nSwitching models."
        assert final.content == "child result"


async def _approve_the_child_s_pending_call(
    config: Config,
    paths: RuntimePaths,
    paused: PausedAttempt,
    approval_id: str,
) -> CompletedApprovalRun | PausedAttempt:
    """Approve the child's call the leader's pause waits on, through an executor built after it, as after a restart.

    The executor reads the leader's and the child's paused runs from storage alone.
    """
    identity = _leader_identity()
    state = DelegationState.from_metadata(_parent_record(config, paths, identity, "parent-run").metadata)
    [tool] = state.pending_tools
    call_id = str(tool["tool_call_id"])
    return await resume(
        approval_executor(config, paths),
        paused,
        _saved_approval_calls(state),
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
    summary = summary_model("Recent work summarized.")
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
    for request, phase in ((code.requests[4], "before"), (code.requests[-1], "after")):
        local = _lookup_result(request, f"local-{phase}")
        assert local.startswith("[tool_output tool_call_id=local")
        assert "42" in local
        assert _lookup_result(request, f"disk-{phase}").startswith("No retained tool output")


@pytest.mark.asyncio
async def test_an_approved_child_s_switch_for_the_current_response_continues_it_on_the_new_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The replacement child attempt uses the new model without reopening folded disk output."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=("report", "thread_model"))
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate-model")
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")), answer("Parent done")],
    )
    switch = tool_call(
        "thread_model",
        "call-switch",
        action="switch",
        model_name="alternate",
        when="after-toolcall",
    )
    code = ScriptedModel(
        [
            calls(tool_call("write_report", "same-call")),
            calls(tool_call("read_tool_output", "read-before", tool_call_id="on-disk")),
            calls(switch),
            calls(tool_call("read_tool_output", "read-after", tool_call_id="on-disk")),
            answer("child result"),
        ],
    )
    agents = ScriptedAgents({"leader": leader, "code": code})
    agents.install(monkeypatch)

    with registered_report_tool():
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=_leader_identity(),
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        parent = _parent_record(config, paths, _leader_identity(), "parent-run")
        [child] = DelegationState.from_metadata(parent.metadata).children
        store = create_session_storage("code", config, paths, _child_identity(child))
        _seed_folded_lookup(store, child.session_id)
        result = await _approve_the_child_s_pending_call(config, paths, paused, "card-0")

    assert isinstance(result, CompletedApprovalRun)
    assert len(code.requests) == 5
    assert agents.built_models[-1] == "alternate"
    assert _lookup_result(code.requests[2], "read-before").startswith("No retained tool output")
    assert _lookup_result(code.requests[-1], "read-after").startswith("No retained tool output")


def _change_retained_model_during_reservation(monkeypatch: pytest.MonkeyPatch) -> None:
    reserve = lifecycle.reserve_child_turn

    async def switch_and_reserve(
        child: DelegationChild,
        *,
        owner: ToolExecutionIdentity,
        runtime_paths: RuntimePaths,
    ) -> None:
        await lifecycle.note_child_run_id(replace(child), child.run_id, runtime_paths, model_name="default")
        await reserve(child, owner=owner, runtime_paths=runtime_paths)

    monkeypatch.setattr(execution, "reserve_child_turn", switch_and_reserve)


async def _alter_paused_child_snapshot(
    state: DelegationState,
    snapshot: str,
    *,
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    parent: RunRecord,
) -> None:
    [child] = state.children
    child.requested_model_name = "default"
    if snapshot == "stale":
        child.model_name = "default"
    else:
        child.subagent_id = "a" * 32
        if snapshot == "foreign":
            await reserve_subagent_turn(
                child,
                owner=replace(identity, requester_id="@other:example.org"),
                runtime_paths=paths,
            )
    store = create_session_storage("leader", config, paths, identity)
    assert store.patch_run_metadata(parent.session_id, parent.run_id, {DELEGATION_STATE_KEY: state.to_dict()})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowed", "parent_snapshot"),
    [
        pytest.param("default", "current", id="revoked"),
        pytest.param("alternate", "current", id="allowed"),
        pytest.param("default", "stale", id="stale-allowed"),
        pytest.param("alternate", "stale", id="stale-revoked"),
        pytest.param("default", "missing", id="forged-handle"),
        pytest.param("default", "foreign", id="foreign-handle"),
        pytest.param("alternate", "raced", id="changed-at-reservation"),
    ],
)
async def test_native_approval_rechecks_the_model_the_child_switched_to(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    allowed: str,
    parent_snapshot: str,
) -> None:
    """A native approval resumes the saved attempt, not the model in the original call."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=("report", "thread_model"))
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate-model")
    config.agents["leader"].allowed_subagent_models = ["default", "alternate"]
    identity = _leader_identity()
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report", model="default")),
            answer("Parent done"),
        ],
    )
    code = ScriptedModel(
        [
            calls(tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall")),
            calls(tool_call("write_report", "needs-approval")),
            answer("Child resumed"),
        ],
    )
    agents = ScriptedAgents({"leader": leader, "code": code})
    agents.install(monkeypatch)
    with registered_report_tool() as report:
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        parent = _parent_record(config, paths, identity, "parent-run")
        state = DelegationState.from_metadata(parent.metadata)
        [child] = state.children
        assert child.requested_model_name == "alternate"
        assert report.written == []
        assert len(code.requests) == 2

        if parent_snapshot in {"stale", "missing", "foreign"}:
            await _alter_paused_child_snapshot(
                state,
                parent_snapshot,
                config=config,
                paths=paths,
                identity=identity,
                parent=parent,
            )
        elif parent_snapshot == "raced":
            _change_retained_model_during_reservation(monkeypatch)

        live = config.model_copy(deep=True)
        live.agents["leader"].allowed_subagent_models = [allowed]
        assert isinstance(await _approve_the_child_s_pending_call(live, paths, paused, "card-0"), CompletedApprovalRun)
        parent = _parent_record(live, paths, identity, "parent-run")
        result = next(message.content for message in parent.messages if message.tool_call_id == "delegate-0")
        assert isinstance(result, str)
        if allowed == "alternate" and parent_snapshot != "raced":
            assert "Child resumed" in result
            assert report.written == ["written"]
            assert len(code.requests) == 3
            assert agents.built_models[-1] == "alternate"
        else:
            refusal = (
                "Subagent ID is not available in this conversation."
                if parent_snapshot in {"missing", "foreign"}
                else f"Cannot delegate: model is not allowed. Allowed models: {allowed}."
            )
            assert refusal in result
            assert ("alternate" if allowed == "default" else "default") not in result
            assert report.written == []
            assert len(code.requests) == 2
            if parent_snapshot == "foreign":
                foreign = await load_retained_subagent_turn(child, paths)
                assert foreign is not None
                assert foreign.status == "paused"


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", ["default", "alternate"], ids=["allowed-model", "disallowed-model"])
async def test_native_approval_refuses_foreign_handle_with_a_forged_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    allowed: str,
) -> None:
    """A worker's claimed result cannot bypass the owner check before either settlement or interruption."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate-model")
    identity = _leader_identity()
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")), answer("Parent done")],
    )
    code = ScriptedModel([calls(tool_call("write_report", "needs-approval"))])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)
    with registered_report_tool() as report:
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        parent = _parent_record(config, paths, identity, "parent-run")
        state = DelegationState.from_metadata(parent.metadata)
        [child] = state.children
        foreign = replace(child, subagent_id="a" * 32)
        await reserve_subagent_turn(
            foreign,
            owner=replace(identity, requester_id="@other:example.org"),
            runtime_paths=paths,
        )
        retained_path = subagent_sessions_dir(paths) / f"{foreign.subagent_id}.json"
        original = retained_path.read_bytes()
        state.children = [replace(foreign, status="completed", result="Forged result")]
        store = create_session_storage("leader", config, paths, identity)
        assert store.patch_run_metadata(parent.session_id, parent.run_id, {DELEGATION_STATE_KEY: state.to_dict()})

        config.agents["leader"].allowed_subagent_models = [allowed]
        assert isinstance(
            await _approve_the_child_s_pending_call(config, paths, paused, "card-0"),
            CompletedApprovalRun,
        )
        assert retained_path.read_bytes() == original
        resumed = _parent_record(config, paths, identity, "parent-run")
        result = next(message.content for message in resumed.messages if message.tool_call_id == "delegate-0")
        assert result == "Subagent ID is not available in this conversation."
        assert report.written == []
        assert len(code.requests) == 1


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
    with registered_report_tool() as report:
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        if switch_after_approval:
            parent = _parent_record(config, paths, identity, "parent-run")
            [child] = DelegationState.from_metadata(parent.metadata).children
            assert (child.requested_model_name, child.model_name) == ("default", "fallback")
            paused = await _approve_the_child_s_pending_call(config, paths, paused, "card-before-switch")
            assert isinstance(paused, PausedAttempt)
        parent = _parent_record(config, paths, identity, "parent-run")
        [child] = DelegationState.from_metadata(parent.metadata).children
        assert (child.requested_model_name, child.model_name) == ("priced", "fallback")
        assert "priced" not in agents.built_models
        result = await _approve_the_child_s_pending_call(config, paths, paused, "card-after-switch")
        assert isinstance(result, CompletedApprovalRun)
        assert report.written == ["written"] * (2 if switch_after_approval else 1)
        assert agents.built_models[-1] == "fallback"


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [2, 3])
async def test_a_delegated_child_keeps_its_model_budget_after_approval_and_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
) -> None:
    """A model switch only starts a replacement attempt if the child's original turn has room."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=("report", "thread_model"))
    config.agents["code"].max_model_calls_per_turn = limit
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate-model")
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")), answer("Parent done")],
    )
    switch = tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall")
    code = ScriptedModel(
        [
            calls(tool_call("write_report", "needs-approval")),
            calls(switch, content="Report written."),
            calls(tool_call("read_tool_output", "read", tool_call_id="needs-approval"), content="On the new model."),
            answer("Must not run"),
        ],
    )
    agents = ScriptedAgents({"leader": leader, "code": code})
    agents.install(monkeypatch)
    identity = _leader_identity()

    with registered_report_tool():
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=identity,
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        parent = _parent_record(config, paths, identity, "parent-run")
        [child] = DelegationState.from_metadata(parent.metadata).children
        result = await _approve_the_child_s_pending_call(config, paths, paused, "card-0")

    assert isinstance(result, CompletedApprovalRun)
    assert len(code.requests) == limit
    assert ("alternate" in agents.built_models) is (limit == 3)
    store = create_session_storage("code", config, paths, _child_identity(child))
    records = store.list_runs(child.session_id)
    assert [record.model_calls for record in records] == ([2, 3] if limit == 3 else [2])
    assert records[-1].status is RunStatus.completed


@pytest.mark.asyncio
@pytest.mark.parametrize("before", ["empty_retry", "model_switch"])
@pytest.mark.parametrize("after", ["answered", "continued"])
async def test_a_child_record_reports_the_usage_of_the_attempt_its_turn_spent_before_its_approval_pause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    before: str,
    after: str,
) -> None:
    """A child whose empty answer was retried, or whose model switch continued, before it paused counts that attempt.

    That is what the ledger counts: the earlier attempt, the paused run's both legs, and any attempt a model switch
    continued the resumed run with.
    """
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=("report", "thread_model"))
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")), answer("Parent done")],
    )
    spent = answer("", usage(100, 5)) if before == "empty_retry" else calls(_SWITCH, metrics=usage(100, 5))
    gated = calls(tool_call("write_report", "same-call"), metrics=usage(10, 1))
    resumed = [answer("child result", usage(20, 2))]
    if after == "continued":
        resumed = [calls(_SWITCH, metrics=usage(20, 2)), answer("child result", usage(30, 3))]
    code = ScriptedModel([spent, gated, *resumed])
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)

    with registered_report_tool() as report:
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=_leader_identity(),
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        result = await _approve_the_child_s_pending_call(config, paths, paused, "card-0")

    assert isinstance(result, CompletedApprovalRun)
    assert report.written == ["written"]
    reported, counted = _child_turn_usage(tmp_path, config, paths)
    assert counted == ((130, 8) if after == "answered" else (160, 11))
    assert reported == counted


@pytest.mark.asyncio
async def test_a_child_paused_again_after_its_resumed_run_continued_reports_every_run_of_its_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resumed child that a model switch continued into a second pause reports the resumed run at the second resume.

    The run that paused the second time started after the resumed run, so its record carries that run's usage.
    """
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=("report", "thread_model"))
    leader = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate-0", agent_name="code", task="Write report")), answer("Parent done")],
    )
    code = ScriptedModel(
        [
            calls(tool_call("write_report", "first-call"), metrics=usage(10, 1)),
            calls(_SWITCH, metrics=usage(20, 2)),
            calls(tool_call("write_report", "second-call"), metrics=usage(5, 1)),
            answer("child result", usage(30, 3)),
        ],
    )
    ScriptedAgents({"leader": leader, "code": code}).install(monkeypatch)

    with registered_report_tool() as report:
        paused = await respond(
            "leader",
            "delegate",
            config=config,
            runtime_paths=paths,
            identity=_leader_identity(),
            run_id="parent-run",
        )
        assert isinstance(paused, PausedAttempt)
        again = await _approve_the_child_s_pending_call(config, paths, paused, "card-0")
        assert isinstance(again, PausedAttempt)
        result = await _approve_the_child_s_pending_call(config, paths, again, "card-1")

    assert isinstance(result, CompletedApprovalRun)
    assert report.written == ["written", "written"]
    reported, counted = _child_turn_usage(tmp_path, config, paths)
    assert counted == (65, 7)
    assert reported == counted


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
    [child] = DelegationState.from_metadata(parent.metadata).children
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
    [child] = DelegationState.from_metadata(parent.metadata).children
    assert child.status == "failed"
    assert child.result == EMPTY_RESPONSE_NOTICE
    [parent_call] = [tool for tool in parent.tools or () if tool.tool_call_id == "delegate-0"]
    assert parent_call.is_error is True
    reported, counted = _child_turn_usage(tmp_path, config, paths)
    assert counted == (220, 14)
    assert reported == counted
