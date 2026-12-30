"""Delegated-run audit adaptation tests."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pytest

from mindroom.ai_run_metadata import build_ai_run_metadata_content
from mindroom.config.agent import AgentConfig, AgentPrivateConfig, AgentPrivateKnowledgeConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.delegation import records
from mindroom.delegation.audit import (
    finish_child_record,
    open_child_audit,
    record_child_event,
    record_child_response,
    start_child_record,
)
from mindroom.delegation.lifecycle import (
    child_run_context,
    observe_child_event,
    running_child_id,
    settle_child_response,
    start_child_turn,
)
from mindroom.delegation.records import DelegationRecordLimitError, DelegationRecordLocator, DelegationRecordOwner
from mindroom.delegation.recovery import interrupt_child, read_child_run
from mindroom.delegation.sessions import reserve_subagent_turn
from mindroom.delegation.state import DelegationChild
from mindroom.delegation.storage import freeze_delegation_storage
from mindroom.history.run_checkpoint import INTERRUPTED_CALL_RESULT, is_recovered_run, save_run_checkpoint
from mindroom.history.storage import new_scope_session
from mindroom.history.types import HistoryScope
from mindroom.llm.events import RunFinished, ToolCompleted, ToolStarted
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import CHILD_BUDGET_STOP, CHILD_CONTEXT_PEAK, RunRecord, RunStatus, TeamRunRecord, ToolExecution
from mindroom.llm.usage import MessageMetrics, RunMetrics, TokenCounts
from mindroom.redaction import REDACTED
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.worker_routing import (
    ToolExecutionIdentity,
    serialize_tool_execution_identity,
)
from mindroom.usage.turn import with_prior_usage
from tests.approval_continuation_helpers import answered_calls
from tests.fakes.scripted_model import tool_call
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.sessions import record_store_threads

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

_CHILD_MODEL = MessageMeta(model=ModelProvenance("test-model", "test-provider"))


def _config() -> Config:
    return Config(
        agents={
            "leader": AgentConfig(display_name="Leader"),
            "child": AgentConfig(display_name="Child"),
        },
        models={"default": ModelConfig(provider="openai", id="test-model")},
    )


def _identity(agent_name: str, session_id: str) -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name=agent_name,
        requester_id="@alice:localhost",
        room_id="!room:localhost",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id=session_id,
    )


def _child() -> DelegationChild:
    identity = _identity("child", "child-session")
    return DelegationChild(
        delegation_id="child-delegation",
        parent_tool_call_id="parent-call",
        caller_agent_name="leader",
        child_agent_name="child",
        task="Inspect the report",
        session_id="child-session",
        run_id="child-run",
        model_name="test-model",
        requested_model_name="test-model",
        depth=1,
        execution_identity=serialize_tool_execution_identity(identity),
        subagent_id="c" * 32,
        agent_mode="standard",
        persona=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [RunStatus.paused, RunStatus.completed, RunStatus.error, RunStatus.cancelled])
async def test_audit_snapshot_cannot_settle_child_or_release_followup(tmp_path: Path, status: RunStatus) -> None:
    """Audit projection cannot change execution state or release a follow-up reservation."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    child = _child()
    await reserve_subagent_turn(child, owner=_identity("leader", "parent-session"), runtime_paths=paths)
    await _start(child, config, paths)
    before_child = asdict(child)
    handle_path = paths.storage_root / "subagent_sessions" / f"{child.subagent_id}.json"
    before_handle = handle_path.read_bytes()
    await record_child_response(
        child,
        RunRecord(run_id=child.run_id, session_id=child.session_id, status=status, content="retained outcome"),
        config=config,
        runtime_paths=paths,
        approval_calls=(),
    )
    assert asdict(child) == before_child
    assert handle_path.read_bytes() == before_handle
    record_dir = await _record_dir(child, config, paths)
    assert not any(event["kind"] == "delegation_finished" for event in _events(record_dir))


async def _start(child: DelegationChild, config: Config, runtime_paths: RuntimePaths) -> None:
    """Start the child's record as the leader's parent run does."""
    await start_child_turn(
        child,
        parent_run_id="parent-run",
        config=config,
        runtime_paths=runtime_paths,
        caller_execution_identity=_identity("leader", "parent-session"),
    )


def _events(record_dir: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in (record_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]


async def _record_dir(child: DelegationChild, config: Config, runtime_paths: RuntimePaths) -> Path:
    locator = DelegationRecordLocator.from_dict(child.record_locator)
    handle = await DelegationRecordOwner(config, runtime_paths).reopen(locator)
    return handle.child_workspace / handle.scoped_path


@pytest.mark.asyncio
async def test_start_child_record_persists_restart_locator_and_source_scope(tmp_path: Path) -> None:
    """Omitting the restart locator or source metadata must fail this test."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()

    await _start(child, config, runtime_paths)

    assert child.record_locator["delegation_id"] == child.delegation_id
    record_dir = await _record_dir(child, config, runtime_paths)
    run = json.loads((record_dir / "run.json").read_text(encoding="utf-8"))
    assert run["parent_run_id"] == "parent-run"
    assert run["parent_tool_call_id"] == "parent-call"
    assert run["source_room_id"] == "!room:localhost"
    assert run["source_thread_id"] == "$thread"
    assert run["requester_id"] == "@alice:localhost"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "identity",
    [_identity("leader", "child-session"), _identity("child", "parent-session")],
    ids=["other-agent", "other-session"],
)
async def test_start_child_record_refuses_an_identity_of_another_child(
    tmp_path: Path,
    identity: ToolExecutionIdentity,
) -> None:
    """An audit record starts only for a child whose retained identity names its own agent and session."""
    child = replace(_child(), execution_identity=serialize_tool_execution_identity(identity))
    runtime_paths = test_runtime_paths(tmp_path)

    with pytest.raises(
        RuntimeError,
        match=r"^Delegation child execution identity does not match its agent or session$",
    ):
        await start_child_record(
            child,
            parent_run_id="parent-run",
            config=_config(),
            runtime_paths=runtime_paths,
            caller_execution_identity=_identity("leader", "parent-session"),
            parent_delegation_id=None,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("removed_config", [False, True])
@pytest.mark.parametrize("status", ["cancelled", "failed"])
async def test_interruption_recovery_preserves_workspace_knowledge_links(
    tmp_path: Path,
    removed_config: bool,
    status: Literal["cancelled", "failed"],
) -> None:
    """Settling audit records must not reconcile workspaces with stripped recovery config."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    child = _child()
    links: list[Path] = []
    for name in ("leader", "child"):
        config.agents[name].private = AgentPrivateConfig(
            per="user",
            knowledge=AgentPrivateKnowledgeConfig(path="docs"),
        )
        resolved = resolve_agent_runtime(name, config, paths, _identity(name, f"{name}-session"), create=True)
        assert resolved.workspace is not None
        link = resolved.workspace.root / "knowledge" / f"__agent_private__:{name}"
        assert link.is_symlink()
        links.append(link)
    child.storage_bindings = freeze_delegation_storage(config, ("leader", "child"))
    await _start(child, config, paths)
    record_dir = await _record_dir(child, config, paths)
    if removed_config:
        config = config.model_copy(update={"agents": {}})

    await interrupt_child(child, config=config, runtime_paths=paths, reason="Interrupted", status=status)

    assert all(link.is_symlink() for link in links)
    run = json.loads((record_dir / "run.json").read_text())
    assert run["status"] == status
    assert run["error"] == "Interrupted"


@pytest.mark.asyncio
async def test_interruption_recovery_keeps_a_settlement_saved_before_a_crash(tmp_path: Path) -> None:
    """Recovering a child from a stale snapshot adopts the settlement that already landed instead of failing on it."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    child = _child()
    await reserve_subagent_turn(child, owner=_identity("leader", "parent-session"), runtime_paths=paths)
    await _start(child, config, paths)
    # The job saved this running snapshot; then cancellation settled the child, and the process died.
    snapshot = replace(child)
    await interrupt_child(child, config=config, runtime_paths=paths, reason="Delegation cancelled.")

    await interrupt_child(snapshot, config=config, runtime_paths=paths, reason="Restarted", status="failed")

    assert (snapshot.status, snapshot.result) == ("cancelled", "Delegation cancelled.")
    run = json.loads((await _record_dir(child, config, paths) / "run.json").read_text())
    assert (run["status"], run["error"]) == ("cancelled", "Delegation cancelled.")


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["failed", "cancelled"])
async def test_a_child_cut_short_mid_call_keeps_its_turn_as_history_its_follow_up_replays(
    tmp_path: Path,
    status: Literal["cancelled", "failed"],
) -> None:
    """A crash's checkpoint, or the row a stop stored, settles as a turn of the child's own calls, each answered."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, paths)
    storage = create_session_storage("child", config, paths, _identity("child", "child-session"))
    session = new_scope_session(session_id=child.session_id, scope=HistoryScope(kind="agent", scope_id="child"))
    call = tool_call("read_file", "read", path="a")
    checkpoint = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        user_id="@alice:localhost",
        agent_id="child",
        messages=[Message(role="user", content="Report"), Message(role="assistant", tool_calls=[call])],
        tools=[ToolExecution(tool_call_id="read", tool_name="read_file", tool_args={"path": "a"})],
    )
    await save_run_checkpoint(storage, session, checkpoint)

    await interrupt_child(child, config=config, runtime_paths=paths, reason="Restarted", status=status)

    stored = await read_child_run(child, config, paths)
    assert stored is not None
    assert (stored.status, stored.error, is_recovered_run(stored)) == (RunStatus.completed, None, True)
    assert [(message.role, message.content) for message in stored.messages] == [
        ("user", "Report"),
        ("assistant", None),
        ("tool", INTERRUPTED_CALL_RESULT),
    ]
    # The handle still says the turn did not finish, and settling it again changes nothing.
    assert (child.status, child.result) == (status, "Restarted")
    await interrupt_child(replace(child, status="running"), config=config, runtime_paths=paths, reason="Again")
    assert await read_child_run(child, config, paths) == stored


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["failed", "cancelled"])
async def test_a_child_recovery_stops_keeps_its_text_and_stores_why_it_stopped_as_its_error(
    tmp_path: Path,
    status: Literal["cancelled", "failed"],
) -> None:
    """Recovery that fails or cancels a child's paused run stores the reason as the run's error, beside its text."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, paths)
    storage = create_session_storage("child", config, paths, _identity("child", "child-session"))
    session = new_scope_session(session_id=child.session_id, scope=HistoryScope(kind="agent", scope_id="child"))
    paused = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        user_id="@alice:localhost",
        agent_id="child",
        status=RunStatus.paused,
        content="Half of the report is inspected.",
    )
    assert storage.save_run(session, paused, record_usage=False) == "written"

    await interrupt_child(child, config=config, runtime_paths=paths, reason="Restarted", status=status)

    stored = await read_child_run(child, config, paths)
    assert stored is not None
    assert (stored.status, stored.content, stored.error) == (
        RunStatus.error if status == "failed" else RunStatus.cancelled,
        "Half of the report is inspected.",
        "Restarted",
    )
    assert (child.status, child.result) == (
        status,
        "Restarted\n\nPartial text (not a final answer):\nHalf of the report is inspected.",
    )
    # A settlement that reads the stored row reports why the child stopped, as the recovery did.
    assert stored.handover_content == "Restarted"


@pytest.mark.asyncio
async def test_a_child_recovery_settles_a_completed_run_with_the_usage_its_turn_spent_before_it(tmp_path: Path) -> None:
    """A child whose run completed before a restart settled it reports the usage its turn spent before that run too.

    The run's record carries that usage, as the turn stored it on the run, such as an empty answer the turn retried.
    """
    config = _config()
    paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, paths)
    storage = create_session_storage("child", config, paths, _identity("child", "child-session"))
    session = new_scope_session(session_id=child.session_id, scope=HistoryScope(kind="agent", scope_id="child"))
    completed = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        user_id="@alice:localhost",
        agent_id="child",
        status=RunStatus.completed,
        content="Report written.",
        messages=[Message(role="assistant", content="Report written.", meta=_CHILD_MODEL)],
        metrics=RunMetrics(tokens=TokenCounts(input_tokens=120, output_tokens=9)),
        metadata=with_prior_usage(None, {"run-1": RunMetrics(tokens=TokenCounts(input_tokens=100, output_tokens=5))}),
    )
    assert storage.save_run(session, completed, record_usage=False) == "written"

    await interrupt_child(child, config=config, runtime_paths=paths, reason="Restarted", status="failed")

    assert (child.status, child.result) == ("completed", "Report written.")
    run = json.loads((await _record_dir(child, config, paths) / "run.json").read_text())
    assert (run["usage"]["input_tokens"], run["usage"]["output_tokens"]) == (220, 14)


@pytest.mark.asyncio
async def test_a_child_recovery_reads_and_rewrites_its_run_in_the_database_s_lane(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recovery reads the child's paused run and saves its stopped run in the database's lane, behind its other work."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, paths)
    storage = create_session_storage("child", config, paths, _identity("child", "child-session"))
    session = new_scope_session(session_id=child.session_id, scope=HistoryScope(kind="agent", scope_id="child"))
    paused = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        user_id="@alice:localhost",
        agent_id="child",
        status=RunStatus.paused,
    )
    assert storage.save_run(session, paused, record_usage=False) == "written"
    threads = record_store_threads(monkeypatch, "get_run_checkpoint", "save_run")

    await interrupt_child(child, config=config, runtime_paths=paths, reason="Restarted", status="failed")

    assert threads["get_run_checkpoint"]
    assert threads["save_run"]
    assert all(name.startswith("conversation-store") for names in threads.values() for name in names), threads


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "result"),
    [
        (RunStatus.completed, ("failed", "Agent returned no terminal answer.")),
        (RunStatus.cancelled, ("cancelled", "Run ended with status cancelled.")),
        (RunStatus.error, ("failed", "Run ended with status error.")),
    ],
)
async def test_a_child_run_that_ends_without_text_settles_with_a_note_for_how_it_ended(
    tmp_path: Path,
    status: RunStatus,
    result: tuple[str, str],
) -> None:
    """A child run that ends with nothing to hand over settles with a note naming how it ended, never a bare status."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, paths)

    await settle_child_response(
        child,
        RunRecord(run_id=child.run_id, session_id=child.session_id, status=status),
        config=config,
        runtime_paths=paths,
    )

    assert (child.status, child.result) == result


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["wrap_up", "stop"])
async def test_restart_recovers_a_budget_decision_from_the_run_before_child_settlement(
    tmp_path: Path,
    decision: Literal["wrap_up", "stop"],
) -> None:
    """A stored run must not depend on the handle being updated after the last request."""
    config, paths, child = _config(), test_runtime_paths(tmp_path), _child()
    await _start(child, config, paths)
    storage = create_session_storage("child", config, paths, _identity("child", "child-session"))
    session = new_scope_session(session_id=child.session_id, scope=HistoryScope(kind="agent", scope_id="child"))
    facts = {"limiting_scope": "explicit_cap", "explicit_cap_usd": 0.10}
    wrapped = decision == "wrap_up"
    response = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        user_id="@alice:localhost",
        agent_id="child",
        status=RunStatus.completed,
        messages=[Message(role="assistant", content='{"ok": true}', meta=_CHILD_MODEL)] if wrapped else [],
        metadata={
            CHILD_BUDGET_STOP: {"decision": decision, "facts": facts | {"child_remaining_usd": 0.5}},
            CHILD_CONTEXT_PEAK: 28479,
        },
    )
    assert storage.save_run(session, response, record_usage=False) == "written"
    assert child.status == "running"
    assert not child.budget_stopped

    await interrupt_child(child, config=config, runtime_paths=paths, reason="Restarted")

    assert child.budget_stopped
    assert child.budget_status == facts | {"child_remaining_usd": None, "can_admit_children": True}
    assert child.runtime_facts["stop_reason"] == "cost_limit"
    assert child.runtime_facts["ctx_peak_tokens"] == 28479
    assert (child.status, child.result) == (
        ("completed", '{"ok": true}') if wrapped else ("failed", "Child stopped at its cost limit.")
    )


# The rows v2026.10.633's recovery stored when it cancelled or failed a paused child that had written text, generated
# by running that release's ``interrupt_child``: each holds the reason as its content and no ``error``.
_RECOVERED_CHILD_ROWS: dict[str, dict[str, Any]] = json.loads(
    (Path(__file__).parent / "fixtures" / "legacy_run_content" / "v2026.10.633_recovered_child_rows.json").read_text(),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "status"),
    [("child_cancelled_by_recovery", "cancelled"), ("child_failed_by_recovery", "failed")],
)
async def test_a_child_row_an_earlier_recovery_stopped_still_settles_with_its_reason(
    tmp_path: Path,
    name: str,
    status: Literal["cancelled", "failed"],
) -> None:
    """A child row an earlier release's recovery cancelled or failed, its reason stored as its content, settles with it."""
    stored = _RECOVERED_CHILD_ROWS[name]
    assert "error" not in stored
    config = _config()
    paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, paths)
    storage = create_session_storage("child", config, paths, _identity("child", "child-session"))
    session = new_scope_session(session_id=child.session_id, scope=HistoryScope(kind="agent", scope_id="child"))
    assert storage.save_run(session, RunRecord.from_dict(stored), record_usage=False) == "written"
    response = await read_child_run(child, config, paths)
    assert response is not None

    await settle_child_response(child, response, config=config, runtime_paths=paths)

    assert (child.status, child.result) == (status, stored["content"])


@pytest.mark.asyncio
async def test_record_child_response_orders_tools_approval_output_usage_and_finish(tmp_path: Path) -> None:
    """Losing full payloads, approval order, deduplication, or terminal state must fail this test."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, runtime_paths)
    completed_tool = ToolExecution(
        tool_call_id="first-tool",
        tool_name="lookup",
        tool_args={"query": "complete query"},
        result="complete result",
    )
    pending_tool = ToolExecution(
        tool_call_id="pending-tool",
        tool_name="shell",
        tool_args={"command": "pwd"},
        requires_confirmation=True,
    )
    paused = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        status=RunStatus.paused,
        content="partial response",
        tools=[completed_tool, pending_tool],
        metrics=RunMetrics(tokens=TokenCounts(input_tokens=5, output_tokens=2)),
    )

    await settle_child_response(child, paused, config=config, runtime_paths=runtime_paths)
    record_dir = await _record_dir(child, config, runtime_paths)
    run_view = record_dir / "run.json"
    run_view.write_text('{"status":"running"}', encoding="utf-8")
    await settle_child_response(child, paused, config=config, runtime_paths=runtime_paths)
    assert json.loads(run_view.read_text(encoding="utf-8"))["status"] == "paused"

    resumed_tool = ToolExecution(
        tool_call_id="pending-tool",
        tool_name="shell",
        tool_args={"command": "pwd"},
        confirmed=True,
        confirmation_note="approved for this call",
        result="/workspace",
    )
    completed = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        status=RunStatus.completed,
        content="final response",
        messages=[Message(role="assistant", content="final response", meta=_CHILD_MODEL)],
        tools=[completed_tool, resumed_tool],
        metrics=RunMetrics(tokens=TokenCounts(input_tokens=8, output_tokens=4)),
    )
    await settle_child_response(
        child,
        completed,
        config=config,
        runtime_paths=runtime_paths,
        approval_calls=answered_calls(["pending-tool"], approved=True),
    )

    events = _events(record_dir)
    kinds = [event["kind"] for event in events]
    assert kinds == [
        "delegation_started",
        "tool_call",
        "tool_result",
        "tool_call",
        "approval_requested",
        "output",
        "usage",
        "approval_decision",
        "tool_result",
        "output",
        "usage",
        "delegation_finished",
    ]
    first_call = next(event for event in events if event["event_id"] == "run:child-run:tool:first-tool:call")
    assert first_call["data"]["arguments"] == {"query": "complete query"}
    first_result = next(event for event in events if event["event_id"] == "run:child-run:tool:first-tool:result")
    assert first_result["data"]["result"] == "complete result"
    decision = next(event for event in events if event["event_id"] == "run:child-run:approval:pending-tool:decision")
    assert decision["data"] == {
        "tool_call_id": "pending-tool",
        "approved": True,
        "reason": None,
    }
    run = json.loads((record_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "completed"
    assert run["output"] == "final response"
    assert child.status == "completed"
    assert child.result == "final response"
    assert run["usage"]["input_tokens"] == 8
    assert run["usage"]["output_tokens"] == 4


@pytest.mark.asyncio
async def test_a_childs_record_keeps_each_decision_its_resume_answered_with_the_reason_given(tmp_path: Path) -> None:
    """Each decided call a resumed child answers is recorded once, in order, as approved or denied with its reason."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, runtime_paths)
    resumed = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        status=RunStatus.completed,
        content="final response",
        messages=[Message(role="assistant", content="final response", meta=_CHILD_MODEL)],
    )

    await settle_child_response(
        child,
        resumed,
        config=config,
        runtime_paths=runtime_paths,
        approval_calls=(
            *answered_calls(["approved-tool"], approved=True),
            *answered_calls(["denied-tool"], approved=False, reason="Not this one"),
        ),
    )

    events = _events(await _record_dir(child, config, runtime_paths))
    assert [(event["event_id"], event["data"]) for event in events if event["kind"] == "approval_decision"] == [
        (
            f"run:{child.run_id}:approval:approved-tool:decision",
            {"tool_call_id": "approved-tool", "approved": True, "reason": None},
        ),
        (
            f"run:{child.run_id}:approval:denied-tool:decision",
            {"tool_call_id": "denied-tool", "approved": False, "reason": "Not this one"},
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("breakdown", [True, False], ids=["per_model", "totals_only"])
async def test_a_childs_usage_is_recorded_as_its_reply_would_publish_it(tmp_path: Path, *, breakdown: bool) -> None:
    """An agent reading a child's record sees the usage shape a reply publishes, not the stored per-model metrics.

    Without a per-model breakdown, the run's own provider and model decide how its cache tokens count.
    """
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, runtime_paths)
    tokens = TokenCounts(input_tokens=8, output_tokens=4, total_tokens=12, cache_read_tokens=100, cache_write_tokens=20)
    if breakdown:
        metrics = RunMetrics(time_to_first_token=0.5, duration=1.5)
        metrics.add(
            MessageMetrics(tokens=tokens),
            model_id="claude-test",
            provider="VertexAI",
        )
    else:
        metrics = RunMetrics(tokens=tokens, time_to_first_token=0.5, duration=1.5)
    response = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        status=RunStatus.completed,
        content="final response",
        messages=[Message(role="assistant", content="final response", meta=_CHILD_MODEL)],
        model="claude-test",
        model_provider="VertexAI",
        metrics=metrics,
    )

    await settle_child_response(child, response, config=config, runtime_paths=runtime_paths)

    published = build_ai_run_metadata_content(
        record=RunRecord(run_id=child.run_id, model="claude-test", model_provider="VertexAI", metrics=metrics),
        config=config,
        model_name="default",
        session_id=child.session_id,
        status=RunStatus.completed,
    )[AI_RUN_METADATA_KEY]["usage"]
    expected = {
        "input_tokens": 8,
        "output_tokens": 4,
        "total_tokens": 12,
        "cache_read_tokens": 100,
        "cache_write_tokens": 20,
        "time_to_first_token": "0.5",
        "duration": "1.5",
        # Claude on Vertex AI counts cache tokens outside its input, so its cache writes are new input.
        "uncached_input_tokens": 28,
    }
    assert published == expected
    record_dir = await _record_dir(child, config, runtime_paths)
    assert next(event for event in _events(record_dir) if event["kind"] == "usage")["data"] == expected
    assert json.loads((record_dir / "run.json").read_text(encoding="utf-8"))["usage"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [RunStatus.completed, RunStatus.paused])
async def test_settlement_finishes_a_full_record_with_its_reserved_terminal_event(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: RunStatus,
) -> None:
    """A finished child still settles when its record is full; a paused one still reports the full record."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, runtime_paths)
    # The start event and one ordinary event fill the record, leaving the slot reserved for the terminal event.
    monkeypatch.setattr(records, "_MAX_EVENTS", 3)
    response = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        status=status,
        content="final response",
        messages=[Message(role="assistant", content="final response", meta=_CHILD_MODEL)],
        tools=[ToolExecution(tool_call_id="lookup-call", tool_name="lookup", tool_args={}, result="found")],
        metrics=RunMetrics(tokens=TokenCounts(input_tokens=8, output_tokens=4)),
    )

    if status == RunStatus.paused:
        with pytest.raises(DelegationRecordLimitError):
            await settle_child_response(child, response, config=config, runtime_paths=runtime_paths)
        return
    await settle_child_response(child, response, config=config, runtime_paths=runtime_paths)

    record_dir = await _record_dir(child, config, runtime_paths)
    assert [event["kind"] for event in _events(record_dir)] == [
        "delegation_started",
        "tool_call",
        "delegation_finished",
    ]
    run = json.loads((record_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "completed"
    assert run["output"] == "final response"
    assert run["usage"]["input_tokens"] == 8
    assert child.status == "completed"


@pytest.mark.asyncio
async def test_a_child_that_edits_its_exported_log_still_settles(tmp_path: Path) -> None:
    """The workspace log is only an export, so a child editing it never fails its own delegation."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, runtime_paths)
    record_dir = await _record_dir(child, config, runtime_paths)
    with (record_dir / "events.jsonl").open("a", encoding="utf-8") as events:
        events.write('{"sequence": 2, "kind": "output", "data": {"content": "edited by the child"}}\n')

    await settle_child_response(
        child,
        RunRecord(
            run_id=child.run_id,
            session_id=child.session_id,
            status=RunStatus.completed,
            content="done",
            messages=[Message(role="assistant", content="done", meta=_CHILD_MODEL)],
        ),
        config=config,
        runtime_paths=runtime_paths,
    )

    assert child.status == "completed"
    assert [event["kind"] for event in _events(record_dir)] == ["delegation_started", "output", "delegation_finished"]
    assert "edited by the child" not in (record_dir / "events.jsonl").read_text(encoding="utf-8")
    assert json.loads((record_dir / "run.json").read_text(encoding="utf-8"))["status"] == "completed"


@pytest.mark.asyncio
async def test_live_observer_records_matching_child_events_once(tmp_path: Path) -> None:
    """Missing live tool data or replaying an event must fail this test; content gets the id of its last chunk."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, runtime_paths)
    tool = ToolExecution(
        tool_call_id="live-tool",
        tool_name="lookup",
        tool_args={"query": "live query"},
        result="live result",
    )
    async with child_run_context(child, config=config, runtime_paths=runtime_paths):
        await observe_child_event(ToolStarted(tool.call))
        await observe_child_event(TextDelta("visible "))
        await observe_child_event(TextDelta("chunk"))
        await observe_child_event(ToolCompleted(tool.call))
        await observe_child_event(ToolCompleted(tool.call))

    events = _events(await _record_dir(child, config, runtime_paths))
    assert [(event["kind"], event["event_id"]) for event in events[1:]] == [
        ("tool_call", "run:child-run:tool:live-tool:call"),
        ("output", "run:child-run:stream:3"),
        ("tool_result", "run:child-run:tool:live-tool:result"),
    ]
    assert events[1]["data"]["arguments"] == {"query": "live query"}
    assert events[2]["data"]["content"] == "visible chunk"
    assert events[3]["data"]["result"] == "live result"


@pytest.mark.asyncio
async def test_finished_snapshot_retries_export_repair_before_backfilling_a_missing_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Successful replay coalesces the remaining duplicates; a failed repair must not suppress the next check."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, runtime_paths)
    audit = await open_child_audit(child, config=config, runtime_paths=runtime_paths)
    tools = [ToolExecution(tool_call_id=f"tool-{i}", tool_name="lookup", result="found") for i in range(3)]
    tools[-1].result = "Authorization: Bearer synthetic-result-secret"
    for tool in tools[:-1]:
        await record_child_event(audit, ToolStarted(tool.call))
        await record_child_event(audit, ToolCompleted(tool.call))
    await record_child_event(audit, ToolStarted(tools[-1].call))

    path = (await _record_dir(child, config, runtime_paths)) / "events.jsonl"
    committed = path.read_bytes()
    path.write_bytes(committed[:-11])
    duplicate_checks = 0
    append_export = records._append_export

    def transient_export_failure(record_fd: int, line: bytes, *, size_before: int) -> bool:
        nonlocal duplicate_checks
        if line:
            assert path.read_bytes() == committed  # A duplicate repaired the short export before this backfill.
        else:
            duplicate_checks += 1
            if duplicate_checks == 1:
                msg = "Transient export failure"
                raise OSError(msg)
        return append_export(record_fd, line, size_before=size_before)

    monkeypatch.setattr(records, "_append_export", transient_export_failure)
    response = RunRecord(run_id=child.run_id, session_id=child.session_id, status=RunStatus.completed, tools=tools)
    await record_child_event(audit, RunFinished(response))

    events = _events(path.parent)
    assert path.read_bytes().startswith(committed)
    assert len(events) == 7  # Start, three live calls, two live results, and one backfill.
    assert events[-1]["event_id"] == "run:child-run:tool:tool-2:result"
    assert events[-1]["data"]["result"] == f"Authorization: Bearer {REDACTED}"
    assert duplicate_checks == 2


@pytest.mark.asyncio
async def test_cancelling_snapshot_repair_does_not_begin_a_later_backfill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation drains an in-flight durable replay and repair, but not a new event later in the snapshot."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, runtime_paths)
    audit = await open_child_audit(child, config=config, runtime_paths=runtime_paths)
    tool = ToolExecution(tool_call_id="interrupted", tool_name="lookup", result="found")
    await record_child_event(audit, ToolStarted(tool.call))
    path = (await _record_dir(child, config, runtime_paths)) / "events.jsonl"
    committed = path.read_bytes()
    path.write_bytes(committed[:-11])

    loop = asyncio.get_running_loop()
    sync_log = records._sync_log

    def cancel_on_sync(handle: records.DelegationRecordHandle) -> None:
        loop.call_soon_threadsafe(replay.cancel)
        sync_log(handle)

    response = RunRecord(run_id=child.run_id, session_id=child.session_id, status=RunStatus.completed, tools=[tool])
    with monkeypatch.context() as fault:
        fault.setattr(records, "_sync_log", cancel_on_sync)
        replay = asyncio.create_task(record_child_event(audit, RunFinished(response)))
        with pytest.raises(asyncio.CancelledError):
            await replay
    assert path.read_bytes() == committed

    await record_child_response(child, response, config=config, runtime_paths=runtime_paths, approval_calls=())
    assert _events(path.parent)[-1]["event_id"] == "run:child-run:tool:interrupted:result"


@pytest.mark.asyncio
async def test_live_observer_flushes_buffered_partial_output_during_cancellation(tmp_path: Path) -> None:
    """Cancellation between content and the next tool must not discard visible partial output."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, runtime_paths)

    async def cancel_during_context() -> None:
        async with child_run_context(child, config=config, runtime_paths=runtime_paths):
            await observe_child_event(TextDelta("partial before cancel"))
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await cancel_during_context()

    events = _events(await _record_dir(child, config, runtime_paths))
    assert events[-1]["kind"] == "output"
    assert events[-1]["event_id"] == "run:child-run:stream:1"
    assert events[-1]["data"]["content"] == "partial before cancel"


@pytest.mark.asyncio
async def test_live_observer_distinguishes_retried_attempt_tool_ids(tmp_path: Path) -> None:
    """Reusing a provider tool ID in a later attempt must retain both attempts."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, runtime_paths)
    tool = ToolExecution(tool_call_id="reused-tool", tool_name="lookup", tool_args={"value": 1})
    first_metrics = RunMetrics(tokens=TokenCounts(input_tokens=9, output_tokens=3))

    async with child_run_context(child, config=config, runtime_paths=runtime_paths):
        await observe_child_event(ToolStarted(tool.call))
        await observe_child_event(
            RunFinished(
                RunRecord(
                    run_id="child-run",
                    session_id=child.session_id,
                    status=RunStatus.completed,
                    content="discarded attempt",
                    metrics=first_metrics,
                ),
            ),
        )
        child.run_id = "retried-run"
        await observe_child_event(ToolStarted(tool.call))

    events = _events(await _record_dir(child, config, runtime_paths))
    assert [event["event_id"] for event in events if event["kind"] == "tool_call"] == [
        "run:child-run:tool:reused-tool:call",
        "run:retried-run:tool:reused-tool:call",
    ]
    assert next(event for event in events if event["kind"] == "output")["data"]["content"] == ("discarded attempt")
    assert next(event for event in events if event["kind"] == "usage")["data"]["input_tokens"] == 9


@pytest.mark.asyncio
async def test_live_observer_numbers_a_resumed_run_past_its_earlier_leg(tmp_path: Path) -> None:
    """A run resumed in a new context keeps its run id, so its numbering continues where the record's left off.

    The record drops an event whose id it already holds; restarting the count would lose the resumed leg's output
    whenever its last chunk lands on an index the earlier leg flushed at.
    """
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, runtime_paths)
    gated = ToolExecution(tool_call_id="gated", tool_name="lookup", tool_args={}, requires_confirmation=True)
    async with child_run_context(child, config=config, runtime_paths=runtime_paths):
        await observe_child_event(TextDelta("first leg"))
        await observe_child_event(ToolStarted(gated.call))
    done = ToolExecution(tool_call_id="gated", tool_name="lookup", tool_args={}, result="ok")
    async with child_run_context(child, config=config, runtime_paths=runtime_paths):
        await observe_child_event(TextDelta("final answer"))
        await observe_child_event(ToolCompleted(done.call))

    events = _events(await _record_dir(child, config, runtime_paths))
    assert [(event["event_id"], event["data"]["content"]) for event in events if event["kind"] == "output"] == [
        ("run:child-run:stream:1", "first leg"),
        ("run:child-run:stream:2", "final answer"),
    ]


@pytest.mark.asyncio
async def test_a_child_whose_last_buffered_output_fails_to_record_still_settles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run that ended settles its child even when the record cannot take the text buffered after its end."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, runtime_paths)
    append_event = DelegationRecordOwner.append_event

    async def refuse_stream_output(
        owner: DelegationRecordOwner,
        handle: records.DelegationRecordHandle,
        event: records.DelegationEvent,
    ) -> None:
        if event.event_id.startswith("run:child-run:stream:"):
            msg = "record is full"
            raise OSError(msg)
        await append_event(owner, handle, event)

    monkeypatch.setattr(DelegationRecordOwner, "append_event", refuse_stream_output)
    finished = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        status=RunStatus.completed,
        content="done",
        messages=[Message(role="assistant", content="done", meta=_CHILD_MODEL)],
    )

    async def run_child() -> None:
        async with child_run_context(child, config=config, runtime_paths=runtime_paths):
            await observe_child_event(RunFinished(finished))
            await observe_child_event(TextDelta("text after the end"))

    with pytest.raises(OSError, match="record is full"):
        await run_child()

    assert (child.status, child.result) == ("completed", "done")
    events = _events(await _record_dir(child, config, runtime_paths))
    assert events[-1]["kind"] == "delegation_finished"
    assert "text after the end" not in json.dumps(events)


@pytest.mark.asyncio
async def test_a_child_context_ends_even_when_its_settlement_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A settlement that raises still ends the child's context, so later events are not attributed to it."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, runtime_paths)

    async def refuse_finish(*_args: object, **_kwargs: object) -> None:
        msg = "record is gone"
        raise OSError(msg)

    monkeypatch.setattr(DelegationRecordOwner, "finish", refuse_finish)
    finished = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        status=RunStatus.completed,
        content="done",
        messages=[Message(role="assistant", content="done", meta=_CHILD_MODEL)],
    )

    async def run_child() -> None:
        async with child_run_context(child, config=config, runtime_paths=runtime_paths):
            await observe_child_event(RunFinished(finished))

    with pytest.raises(OSError, match="record is gone"):
        await run_child()

    assert running_child_id() is None
    assert child.status == "completed"


@pytest.mark.asyncio
async def test_an_inner_child_context_hands_later_events_back_to_its_outer_child(tmp_path: Path) -> None:
    """A nested child's events go to its own record, and the outer child's events after it to the outer's."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    outer = _child()
    inner = replace(
        _child(),
        delegation_id="inner-delegation",
        parent_tool_call_id="inner-call",
        session_id="inner-session",
        run_id="inner-run",
        execution_identity=serialize_tool_execution_identity(_identity("child", "inner-session")),
        subagent_id="d" * 32,
    )
    for child in (outer, inner):
        await _start(child, config, runtime_paths)
    outer_tool = ToolExecution(tool_call_id="outer-tool", tool_name="lookup", tool_args={}, result="outer result")
    inner_tool = ToolExecution(tool_call_id="inner-tool", tool_name="lookup", tool_args={})

    async with child_run_context(outer, config=config, runtime_paths=runtime_paths):
        await observe_child_event(ToolStarted(outer_tool.call))
        async with child_run_context(inner, config=config, runtime_paths=runtime_paths):
            assert running_child_id() == "inner-delegation"
            await observe_child_event(TextDelta("inner text"))
            await observe_child_event(ToolStarted(inner_tool.call))
        assert running_child_id() == "child-delegation"
        await observe_child_event(TextDelta("outer text"))
        await observe_child_event(ToolCompleted(outer_tool.call))
    assert running_child_id() is None

    outer_events = _events(await _record_dir(outer, config, runtime_paths))
    inner_events = _events(await _record_dir(inner, config, runtime_paths))
    assert [(event["kind"], event["event_id"]) for event in outer_events[1:]] == [
        ("tool_call", "run:child-run:tool:outer-tool:call"),
        ("output", "run:child-run:stream:2"),
        ("tool_result", "run:child-run:tool:outer-tool:result"),
    ]
    assert outer_events[2]["data"]["content"] == "outer text"
    assert [(event["kind"], event["event_id"]) for event in inner_events[1:]] == [
        ("output", "run:inner-run:stream:1"),
        ("tool_call", "run:inner-run:tool:inner-tool:call"),
    ]
    assert inner_events[1]["data"]["content"] == "inner text"


@pytest.mark.asyncio
async def test_a_terminal_record_of_another_run_is_neither_the_childs_evidence_nor_in_its_record(
    tmp_path: Path,
) -> None:
    """Only a record of the child's current run and session settles it or reaches its audit, and only it is numbered."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, runtime_paths)
    foreign_records = (
        RunRecord(run_id="other-run", session_id=child.session_id, status=RunStatus.completed, content="other run"),
        RunRecord(run_id=child.run_id, session_id="other-session", status=RunStatus.completed, content="other session"),
        TeamRunRecord(
            run_id=child.run_id,
            session_id=child.session_id,
            status=RunStatus.completed,
            content="team run",
            team_id="team",
        ),
    )

    async with child_run_context(child, config=config, runtime_paths=runtime_paths) as observation:
        for record in foreign_records:
            await observe_child_event(RunFinished(record))
        await observe_child_event(TextDelta("own text"))
        assert observation.response is None

    assert child.status == "running"
    events = _events(await _record_dir(child, config, runtime_paths))
    assert [(event["kind"], event["event_id"]) for event in events[1:]] == [("output", "run:child-run:stream:1")]
    assert events[1]["data"]["content"] == "own text"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["failed", "cancelled", "denied"])
async def test_finish_child_record_settles_non_success_outcome_idempotently(
    status: str,
    tmp_path: Path,
) -> None:
    """Converting a failed, cancelled, or denied child into success must fail this test."""
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, runtime_paths)
    child.status = status
    child.result = f"child {status}"

    first_receipt = await finish_child_record(child, config=config, runtime_paths=runtime_paths)
    second_receipt = await finish_child_record(child, config=config, runtime_paths=runtime_paths)

    assert first_receipt == second_receipt
    record_dir = await _record_dir(child, config, runtime_paths)
    run = json.loads((record_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == status
    assert run["output"] is None
    assert run["error"] == f"child {status}"
    assert [event["kind"] for event in _events(record_dir)].count("delegation_finished") == 1
