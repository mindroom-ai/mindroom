"""Restart cleanup follows exact retained attempts without crossing follow-up turns."""

from __future__ import annotations

import json
import sqlite3
from contextlib import ExitStack, closing
from dataclasses import replace
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from mindroom.budgets.run_budget import BudgetLimit
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.database import StoreDatabaseConfig
from mindroom.delegation.audit import start_child_record
from mindroom.delegation.lifecycle import (
    child_run_context,
    finish_child_turn,
    note_child_run_id,
    reserve_child_turn,
    settle_child_response,
    start_child_turn,
)
from mindroom.delegation.records import DelegationRecordLocator, DelegationRecordOwner
from mindroom.delegation.recovery import _cancel_delegations, interrupt_child, read_child_checkpoint, read_child_run
from mindroom.delegation.sessions import reserve_subagent_turn
from mindroom.delegation.state import (
    DELEGATION_STATE_KEY,
    RESTART_INTERRUPTION_REASON,
    DelegationState,
    child_scope,
    interrupted_by_restart,
)
from mindroom.delegation.storage import freeze_delegation_storage, open_child_storage
from mindroom.history.request_messages import scope_history_messages
from mindroom.history.run_checkpoint import save_run_checkpoint
from mindroom.history.storage import new_scope_session
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.runs import CHILD_BUDGET_STOP, RunRecord, RunStatus, ToolExecution
from mindroom.llm.usage import Decoded, ProviderCall, RunMetrics, TokenCounts
from mindroom.redaction import redact_sensitive_text
from mindroom.runtime_env_policy import SESSION_STORAGE_PATH_ENV
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.session_storage.agent_storage import agent_session_database_path, create_session_storage
from mindroom.session_storage.schema import LOG_VERSION
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from tests.approval_continuation_helpers import answered_calls
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.test_delegation_audit import _child, _config, _identity, _record_dir, _start
from tests.usage_helpers import usage_rows

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase


@pytest.mark.asyncio
async def test_read_private_children_in_one_sessions_directory(
    tmp_path: Path,
    conversation_database: ResolvedStoreDatabase,
) -> None:
    """Read each frozen private agent's run even when both named databases share a sessions directory."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    volume = tmp_path / "session-volume"
    shared_state = volume / "shared"
    shared_state.mkdir(parents=True)
    paths = replace(paths, process_env={**paths.process_env, SESSION_STORAGE_PATH_ENV: str(volume)})
    if conversation_database.database_url is not None:
        paths = replace(
            paths,
            process_env={**paths.process_env, "TEST_DATABASE_URL": conversation_database.database_url},
        )
        config.session_storage = StoreDatabaseConfig(
            backend="postgres",
            database_url_env="TEST_DATABASE_URL",
            postgres_schema=conversation_database.postgres_schema,
        )
    children = []
    for agent, spec in config.agents.items():
        spec.private = AgentPrivateConfig(per="user")
        child = replace(_child(), child_agent_name=agent)
        identity = _identity(agent, child.session_id)
        child.execution_identity = serialize_tool_execution_identity(identity)
        child.storage_bindings = freeze_delegation_storage(config, (agent,))
        resolved = resolve_agent_storage(agent, config, paths, identity)
        before = set(tmp_path.rglob("*"))
        assert await read_child_run(child, config, paths) is None
        assert not resolved.state_root.exists()
        assert set(tmp_path.rglob("*")) == before
        resolved.session_state_root.parent.mkdir(parents=True, exist_ok=True)
        resolved.session_state_root.symlink_to(shared_state, target_is_directory=True)
        store = create_session_storage(agent, config, paths, identity)
        assert store.path.parent == shared_state.resolve() / "sessions"
        store.save_run(
            new_scope_session(session_id=child.session_id, scope=child_scope(child)),
            RunRecord(run_id=child.run_id, session_id=child.session_id, user_id=identity.requester_id, content=agent),
            record_usage=False,
        )
        children.append(child)

    for child in children:
        run = await read_child_run(child, config, paths)
        assert run is not None
        assert run.content == child.child_agent_name


@pytest.mark.asyncio
@pytest.mark.parametrize("linked_agents", [False, True], ids=["plain-agents", "linked-agents"])
@pytest.mark.parametrize("target", ["direct", "sibling", "outside", "agents"])
async def test_read_child_ignores_linked_workspace_scopes(tmp_path: Path, target: str, linked_agents: bool) -> None:
    """Neither a linked workspace scope nor a linked workspace namespace affects a primary database read."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    agent_name = {"direct": "agent_a", "outside": "escape"}.get(target, "alias_agent")
    config.agents[agent_name] = AgentConfig(display_name=agent_name)
    agents_root = paths.storage_root / "agents"
    agents_root.parent.mkdir(parents=True, exist_ok=True)
    if linked_agents:
        volume = tmp_path / "agents-volume"
        volume.mkdir()
        agents_root.symlink_to(volume, target_is_directory=True)
    else:
        agents_root.mkdir()
    if target != "direct":
        alias_targets = {"sibling": agents_root / "agent_a", "outside": tmp_path / "outside", "agents": agents_root}
        state_root = alias_targets[target]
        state_root.mkdir(exist_ok=True)
        (agents_root / agent_name).symlink_to(state_root, target_is_directory=True)

    child = replace(_child(), child_agent_name=agent_name)
    identity = _identity(agent_name, child.session_id)
    child.execution_identity = serialize_tool_execution_identity(identity)
    child.storage_bindings = freeze_delegation_storage(config, (agent_name,))
    before = sorted(tmp_path.rglob("*"))
    assert await read_child_run(child, config, paths) is None
    assert sorted(tmp_path.rglob("*")) == before

    store = open_child_storage(config, paths, identity)
    assert store.path.is_relative_to(paths.storage_root / "agent_state" / "agents")
    store.save_run(
        new_scope_session(session_id=child.session_id, scope=child_scope(child)),
        RunRecord(run_id=child.run_id, session_id=child.session_id, user_id=identity.requester_id, content="retained"),
        record_usage=False,
    )

    run = await read_child_run(child, config, paths)
    assert run is not None
    assert (run.run_id, run.content) == (child.run_id, "retained")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "layout",
    ["empty", "empty-with-wal", "1-byte-with-wal", "older", "missing-meta", "invalid-meta", "corrupt"],
)
async def test_read_child_does_not_prepare_an_unusable_database(tmp_path: Path, layout: str) -> None:
    """An unusable database and its sidecars stay byte-for-byte unchanged, with no new files."""
    config, paths, child = _config(), test_runtime_paths(tmp_path), _child()
    path = create_session_storage("child", config, paths, _identity("child", child.session_id)).path
    raw_databases = {
        "empty": b"",
        "empty-with-wal": b"",
        "1-byte-with-wal": b"\x00",
        "corrupt": b"Not a database".ljust(100, b"\x00"),
    }
    if layout in raw_databases:
        path.write_bytes(raw_databases[layout])
    else:
        with closing(sqlite3.connect(path, isolation_level=None)) as connection:
            if layout == "older":
                connection.execute("UPDATE child_sessions_log_meta SET version = ?", (LOG_VERSION - 1,))
            elif layout == "invalid-meta":
                connection.execute("UPDATE child_sessions_log_meta SET version = 'invalid'")
            else:
                connection.execute("DELETE FROM child_sessions_log_meta")
    if layout in ("empty-with-wal", "1-byte-with-wal"):
        path.with_name(f"{path.name}-wal").write_bytes(b"Existing WAL bytes")
    before = {entry.name: entry.read_bytes() for entry in path.parent.iterdir()}

    if layout in ("1-byte-with-wal", "corrupt"):
        with pytest.raises(sqlite3.DatabaseError):
            await read_child_run(child, config, paths)
    else:
        assert await read_child_run(child, config, paths) is None
    assert {entry.name: entry.read_bytes() for entry in path.parent.iterdir()} == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("journal_mode", "keep_writer"),
    [("delete", False), ("wal", True), ("wal", False)],
    ids=["rollback", "wal-active", "wal-closed"],
)
async def test_read_child_from_sqlite_session_database(tmp_path: Path, journal_mode: str, keep_writer: bool) -> None:
    """Read a stored run in rollback mode and in WAL mode before and after checkpointing."""
    config, paths, child = _config(), test_runtime_paths(tmp_path), _child()
    identity = _identity("child", child.session_id)
    store = create_session_storage("child", config, paths, identity)

    with ExitStack() as connections:
        writer = connections.enter_context(closing(sqlite3.connect(store.path)))
        assert writer.execute(f"PRAGMA journal_mode = {journal_mode}").fetchone() == (journal_mode,)
        if keep_writer:
            # Pin the pre-save snapshot so SQLite cannot checkpoint the new frames during the save.
            writer.execute("BEGIN")
            assert writer.execute("SELECT version FROM child_sessions_log_meta").fetchone() == (LOG_VERSION,)
        before_save = store.path.read_bytes()
        store.save_run(
            new_scope_session(session_id=child.session_id, scope=child_scope(child)),
            RunRecord(
                run_id=child.run_id,
                session_id=child.session_id,
                user_id=identity.requester_id,
                content="retained",
            ),
            record_usage=False,
        )
        if keep_writer:
            writer.rollback()
            writer.execute("BEGIN IMMEDIATE")
            assert store.path.with_name(f"{store.path.name}-wal").stat().st_size > 0
            assert store.path.read_bytes() == before_save
        else:
            connections.close()
            assert set(store.path.parent.iterdir()) == {store.path}
        if journal_mode == "wal":
            assert store.path.read_bytes()[18:20] == b"\x02\x02"
        before_read = set(store.path.parent.iterdir())

        run = await read_child_run(child, config, paths)

        assert run is not None
        assert (run.run_id, run.content) == (child.run_id, "retained")
        if journal_mode == "delete":
            assert set(store.path.parent.iterdir()) == before_read


@pytest.mark.asyncio
async def test_child_checkpoint_does_not_hide_requester_identity_mismatch(tmp_path: Path) -> None:
    """A checkpoint for the wrong requester is an integrity failure, not missing storage."""
    config, paths, child = _config(), test_runtime_paths(tmp_path), _child()
    store = open_child_storage(config, paths, _identity("child", child.session_id))
    store.save_run(
        new_scope_session(session_id=child.session_id, scope=child_scope(child)),
        RunRecord(run_id=child.run_id, session_id=child.session_id, user_id="@other:example.test"),
        record_usage=False,
    )

    with pytest.raises(RuntimeError, match="outside its requester identity"):
        await read_child_checkpoint(child, config, paths, latest=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["database", "sessions", "state"])
async def test_read_child_never_creates_a_missing_link_target(tmp_path: Path, entry: str) -> None:
    """A dangling database or sessions link reads as missing; a state root outside the namespace is refused."""
    config, paths, child = _config(), test_runtime_paths(tmp_path), _child()
    path = agent_session_database_path("child", config, paths, _identity("child", child.session_id))
    link = {"database": path, "sessions": path.parent, "state": path.parents[1]}[entry]
    link.parent.mkdir(parents=True)
    link.symlink_to(tmp_path / "missing", target_is_directory=entry != "database")

    if entry == "state":
        with pytest.raises(ValueError, match="link"):
            await read_child_run(child, config, paths)
    else:
        assert await read_child_run(child, config, paths) is None
        assert await read_child_checkpoint(child, config, paths, latest=False) == (child, Decoded(None))
    assert not (tmp_path / "missing").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("target_is_file", [False, True], ids=["dangling", "file"])
async def test_read_child_ignores_unusable_workspace_namespace(tmp_path: Path, target_is_file: bool) -> None:
    """A broken workspace namespace does not affect a non-creating primary database probe."""
    config, paths, child = _config(), test_runtime_paths(tmp_path), _child()
    agents_root = paths.storage_root / "agents"
    target = tmp_path / "agents-volume"
    if target_is_file:
        target.write_bytes(b"Not a directory")
    agents_root.parent.mkdir(parents=True, exist_ok=True)
    agents_root.symlink_to(target, target_is_directory=True)
    before = sorted(tmp_path.rglob("*"))

    assert await read_child_run(child, config, paths) is None
    if target_is_file:
        assert target.read_bytes() == b"Not a directory"
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.asyncio
async def test_interrupting_an_empty_child_checkpoint_records_settled_usage(tmp_path: Path) -> None:
    """A restarted child keeps its settled request in the ledger without replaying the empty turn."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    child = _child()
    await _start(child, config, paths)
    identity = _identity("child", child.session_id)
    storage = create_session_storage("child", config, paths, identity)
    scope = child_scope(child)
    session = new_scope_session(session_id=child.session_id, scope=scope)
    tokens = TokenCounts(input_tokens=7, output_tokens=11, total_tokens=18)
    call = ProviderCall(
        provider_attempt_id="child-attempt",
        provider="openai",
        started_at=1,
        duration_ms=25,
        outcome="completed",
        tokens=tokens,
    )
    checkpoint = RunRecord(
        run_id=child.run_id,
        agent_id="child",
        session_id=child.session_id,
        user_id=identity.requester_id,
        messages=[Message(role="user", content="Inspect the report")],
        metrics=RunMetrics(tokens=tokens),
        provider_calls=[call],
    )
    await save_run_checkpoint(storage, session, checkpoint)
    assert not usage_rows(storage, child.run_id)

    await interrupt_child(child, config=config, runtime_paths=paths, reason="Restarted", status="failed")

    [ledger] = usage_rows(storage, child.run_id)
    assert ledger["metrics"]["total_tokens"] == 18
    assert storage.run_provider_calls(child.session_id, [child.run_id], include_members=False).value == (call,)
    assert (child.status, child.result) == ("failed", "Restarted")
    [stored] = storage.list_runs(child.session_id)
    assert (stored.status, stored.error) == (RunStatus.error, "Restarted")
    assert not scope_history_messages(
        [stored],
        scope=scope,
        num_history_runs=None,
        num_history_messages=None,
        max_tool_calls_from_history=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("followup", [False, True])
@pytest.mark.parametrize("removed_config", [False, True])
async def test_restart_cleanup_uses_latest_attempt_of_the_same_delegation(  # noqa: PLR0915
    tmp_path: Path,
    followup: bool,
    removed_config: bool,
) -> None:
    """A stale parent must settle its advanced attempt and descendants, but never a later turn."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    owner = _identity("leader", "parent-session")
    child = _child()
    child.subagent_id = uuid4().hex
    child.storage_bindings = freeze_delegation_storage(config, ("leader", "child"))
    await start_child_turn(
        child,
        parent_run_id="parent-run",
        config=config,
        runtime_paths=paths,
        caller_execution_identity=owner,
    )
    await reserve_subagent_turn(child, owner=owner, runtime_paths=paths)
    # The parent's last checkpoint still points at the previously paused attempt.
    child.status = "paused"
    parent = RunRecord(
        run_id="parent-run",
        metadata={DELEGATION_STATE_KEY: DelegationState(children=[child]).to_dict()},
    )
    original = replace(child)
    completed = RunRecord(
        agent_id="child",
        run_id=child.run_id,
        session_id=child.session_id,
        user_id=owner.requester_id,
        status=RunStatus.completed,
        content="Previous attempt finished",
        messages=[
            Message(
                role="assistant",
                content="Previous attempt finished",
                meta=MessageMeta(model=ModelProvenance("m", "p")),
            ),
        ],
    )
    if followup:
        await settle_child_response(child, completed, config=config, runtime_paths=paths)
        child = replace(
            child,
            delegation_id=uuid4().hex,
            previous_delegation_id=child.delegation_id,
            status="running",
            result=None,
            record_locator={},
        )
        await start_child_turn(
            child,
            parent_run_id="followup-parent-run",
            config=config,
            runtime_paths=paths,
            caller_execution_identity=owner,
        )
        await reserve_subagent_turn(child, owner=owner, runtime_paths=paths)
    await note_child_run_id(child, "advanced-run", paths, model_name="advanced-model")

    descendant = replace(
        child,
        delegation_id=uuid4().hex,
        subagent_id=uuid4().hex,
        previous_delegation_id=None,
        caller_agent_name="child",
        session_id="descendant-session",
        run_id="descendant-run",
        depth=2,
        execution_identity=serialize_tool_execution_identity(_identity("child", "descendant-session")),
        record_locator={},
        status="paused",
    )
    locator = await start_child_record(
        descendant,
        parent_run_id=child.run_id,
        config=config,
        runtime_paths=paths,
        caller_execution_identity=_identity("child", child.session_id),
        parent_delegation_id=child.delegation_id,
    )
    descendant.record_locator = locator.to_dict()
    await reserve_subagent_turn(
        descendant,
        owner=_identity("child", child.session_id),
        runtime_paths=paths,
    )
    advanced = RunRecord(
        agent_id="child",
        run_id=child.run_id,
        session_id=child.session_id,
        user_id=owner.requester_id,
        status=RunStatus.paused,
        metadata={DELEGATION_STATE_KEY: DelegationState(children=[descendant]).to_dict()},
    )
    nested = RunRecord(
        agent_id="child",
        run_id=descendant.run_id,
        session_id=descendant.session_id,
        user_id=owner.requester_id,
        status=RunStatus.paused,
        tools=[ToolExecution(tool_call_id="pending", tool_name="shell", requires_confirmation=True)],
    )
    storage = create_session_storage("child", config, paths, _identity("child", child.session_id))
    rows = {
        turn.session_id: ConversationSession(
            kind="agent",
            session_id=turn.session_id,
            owner_id="child",
        )
        for turn in (child, descendant)
    }
    for run in (completed, advanced, nested):
        assert run.session_id is not None
        storage.save_run(rows[run.session_id], run, record_usage=False)
    record_dir = await _record_dir(child, config, paths)
    if removed_config:
        config = config.model_copy(update={"agents": {}})

    # Exact approval-source reads must still address the original attempt.
    original_run = await read_child_run(original, config, paths)
    assert original_run is not None
    assert original_run.content == "Previous attempt finished"
    await _cancel_delegations(parent, config=config, runtime_paths=paths, reason="Stopped after restart")

    retained = DelegationState.from_metadata(parent.metadata).children[0]
    assert retained.run_id == ("child-run" if followup else "advanced-run")
    assert retained.status == ("completed" if followup else "cancelled")
    assert retained.model_name == ("test-model" if followup else "advanced-model")
    assert retained.requested_model_name == ("test-model" if followup else "advanced-model")
    for turn in (child, descendant):
        result = await read_child_run(turn, config, paths)
        assert result is not None
        assert result.status == (RunStatus.paused if followup else RunStatus.cancelled)
        if not followup:
            assert (result.content, result.error) == (None, "Stopped after restart")
            assert not any(tool.is_paused for tool in result.tools or ())
    handle = json.loads((paths.storage_root / "subagent_sessions" / f"{child.subagent_id}.json").read_text())["child"]
    assert handle["delegation_id"] == child.delegation_id
    assert handle["run_id"] == "advanced-run"
    assert handle["model_name"] == "advanced-model"
    assert handle["requested_model_name"] == "advanced-model"
    assert handle["status"] == ("running" if followup else "cancelled")
    audit = json.loads((record_dir / "run.json").read_text())
    assert audit["status"] == ("running" if followup else "cancelled")
    original_run = await read_child_run(original, config, paths)
    assert original_run is not None
    assert original_run.status == RunStatus.completed


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped_in_snapshot", [False, True])
async def test_recovery_keeps_budget_stop_from_either_snapshot(tmp_path: Path, stopped_in_snapshot: bool) -> None:
    """Settling a stale job view preserves evidence of a budget stop from the retained turn or the job itself."""
    paths, config = test_runtime_paths(tmp_path), _config()
    retained = replace(_child(), budget_stopped=stopped_in_snapshot)
    stale = replace(retained, budget_stopped=not stopped_in_snapshot)
    await reserve_child_turn(retained, owner=_identity("leader", "parent-session"), runtime_paths=paths)
    await _start(retained, config, paths)

    await interrupt_child(stale, config=config, runtime_paths=paths, reason="Restarted")

    assert stale.budget_stopped


@pytest.mark.asyncio
async def test_restart_settles_checkpointed_budget_wrap_up_without_continuing(tmp_path: Path) -> None:
    """Even with headroom left, a checkpointed tool-free wrap-up must not resume as normal work."""
    paths, config = test_runtime_paths(tmp_path), _config()
    child = replace(_child(), max_cost_usd=0.10)
    await reserve_child_turn(child, owner=_identity("leader", "parent-session"), runtime_paths=paths)
    await _start(child, config, paths)
    stop = {
        "limiting_scope": "explicit_cap",
        "binding_spend_usd": 0.092,
        "binding_cap_usd": 0.10,
        "binding_remaining_usd": 0.008,
    }
    identity = _identity(child.child_agent_name, child.session_id)
    run = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        user_id=identity.requester_id,
        status=RunStatus.running,
        content="Findings before the restart",
        metadata={CHILD_BUDGET_STOP: {"decision": "wrap_up", "facts": stop}},
    )
    session = new_scope_session(session_id=child.session_id, scope=child_scope(child))
    store = open_child_storage(config, paths, identity)
    store.save_run(session, run, record_usage=False)

    reason = RESTART_INTERRUPTION_REASON
    await interrupt_child(child, config=config, runtime_paths=paths, reason=reason, status="failed")

    assert child.status == "failed"
    assert not interrupted_by_restart(child)
    assert child.budget_stopped
    assert child.budget_status == stop | {"can_admit_children": True, "child_remaining_usd": None}
    assert child.runtime_facts["stop_reason"] == "cost_limit"
    assert "Partial text (not a final answer):\nFindings before the restart" in (child.result or "")


@pytest.mark.asyncio
async def test_settling_pre_marker_run_preserves_live_child_budget_stop(tmp_path: Path) -> None:
    """Settling a pre-marker run must not erase the job snapshot's budget evidence."""
    paths, config = test_runtime_paths(tmp_path), _config()
    child = replace(_child(), budget_stopped=True)
    await _start(child, config, paths)
    response = RunRecord(run_id=child.run_id, session_id=child.session_id, status=RunStatus.completed)

    await settle_child_response(child, response, config=config, runtime_paths=paths)

    assert child.budget_stopped
    assert child.runtime_facts["stop_reason"] == "cost_limit"


@pytest.mark.asyncio
async def test_budget_cancellation_only_marks_undispatched_approval_calls(tmp_path: Path) -> None:
    """The terminal checkpoint proves a pending approval did not run, not an external or finished call."""
    paths, config = test_runtime_paths(tmp_path), _config()
    child = _child()
    await reserve_child_turn(child, owner=_identity("leader", "parent-session"), runtime_paths=paths)
    await _start(child, config, paths)
    identity = _identity(child.child_agent_name, child.session_id)
    run = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        user_id=identity.requester_id,
        status=RunStatus.paused,
        tools=[
            ToolExecution(tool_call_id="pending", tool_name="write", requires_confirmation=True),
            ToolExecution(
                tool_call_id="external",
                tool_name="write",
                requires_confirmation=True,
                external_execution_required=True,
            ),
            ToolExecution(tool_call_id="finished", tool_name="write", result="already wrote"),
        ],
    )
    store = open_child_storage(config, paths, identity)
    session = new_scope_session(session_id=child.session_id, scope=child_scope(child))
    store.save_run(session, run, record_usage=False)

    await interrupt_child(
        child,
        config=config,
        runtime_paths=paths,
        reason="Stopped at the workflow cost limit",
        budget_stop=BudgetLimit("explicit_cap", 1.25, 1.0),
        workflow_budget_stop=True,
        undispatched_call_ids=frozenset({"pending", "external", "finished"}),
    )

    stored = await read_child_run(child, config, paths)
    assert stored is not None
    assert stored.status is RunStatus.cancelled
    assert stored.child_workflow_budget_stop
    assert stored.tools is not None
    pending, external, finished = stored.tools
    assert pending.to_dict()["never_started"] is True
    assert "never_started" not in external.to_dict()
    assert "never_started" not in finished.to_dict()
    assert finished.result == "already wrote"


@pytest.mark.asyncio
async def test_reservation_adopts_distinct_budgeted_and_requested_models(tmp_path: Path) -> None:
    """Advancing an attempt on the same budgeted model does not turn the downgrade into a model switch."""
    paths = test_runtime_paths(tmp_path)
    owner = _identity("leader", "parent-session")
    child = replace(_child(), model_name="budget-model", requested_model_name="requested-model")
    stale = replace(child, model_name="stale-model", requested_model_name="stale-request", status="paused")
    await reserve_child_turn(child, owner=owner, runtime_paths=paths)
    await note_child_run_id(child, "advanced-run", paths, model_name="budget-model")

    await reserve_child_turn(stale, owner=owner, runtime_paths=paths)

    assert (stale.run_id, stale.model_name, stale.requested_model_name) == (
        "advanced-run",
        "budget-model",
        "requested-model",
    )
    assert stale.status == "paused"

    followup = replace(child, delegation_id="follow-up")
    with pytest.raises(ValueError, match="Cannot adopt a retained attempt from a different delegation turn"):
        stale.adopt_retained_attempt(followup)


@pytest.mark.asyncio
async def test_start_child_turn_records_live_audit_parent(tmp_path: Path) -> None:
    """Audit ancestry comes from the active child scope, not a caller-supplied ID."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    parent = _child()
    await start_child_turn(
        parent,
        parent_run_id="parent-run",
        config=config,
        runtime_paths=paths,
        caller_execution_identity=_identity("leader", "parent-session"),
    )
    nested = replace(parent, delegation_id="nested", caller_agent_name="child", depth=2, record_locator={})
    async with child_run_context(parent, config=config, runtime_paths=paths):
        await start_child_turn(
            nested,
            parent_run_id=parent.run_id,
            config=config,
            runtime_paths=paths,
            caller_execution_identity=_identity("child", parent.session_id),
        )

    for child, parent_id in ((parent, None), (nested, parent.delegation_id)):
        record_dir = await _record_dir(child, config, paths)
        assert json.loads((record_dir / "run.json").read_text())["parent_delegation_id"] == parent_id


@pytest.mark.asyncio
async def test_a_failed_child_settled_from_its_stored_record_hands_over_its_redacted_reason(tmp_path: Path) -> None:
    """A child's failed run read back after a restart has only its stored content, the raw error; it is redacted."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    child = _child()
    child.storage_bindings = freeze_delegation_storage(config, ("leader", "child"))
    await start_child_turn(
        child,
        parent_run_id="parent-run",
        config=config,
        runtime_paths=paths,
        caller_execution_identity=_identity("leader", "parent-session"),
    )
    raw = "provider down: api_key=example-secret"
    stored = RunRecord.from_dict(
        RunRecord(run_id=child.run_id, session_id=child.session_id, status=RunStatus.error, content=raw).to_dict(),
    )

    await settle_child_response(child, stored, config=config, runtime_paths=paths)

    assert (child.status, child.result) == ("failed", redact_sensitive_text(raw))
    assert "example-secret" not in str(child.result)


@pytest.mark.asyncio
async def test_a_child_that_plants_a_directory_over_its_record_export_is_still_settled(tmp_path: Path) -> None:
    """The approval decision commits, and cancelling from a stale parent snapshot of a failed child returns."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    child = _child()
    child.storage_bindings = freeze_delegation_storage(config, ("leader", "child"))
    await start_child_turn(
        child,
        parent_run_id="parent-run",
        config=config,
        runtime_paths=paths,
        caller_execution_identity=_identity("leader", "parent-session"),
    )
    handle = await DelegationRecordOwner(config, paths).reopen(DelegationRecordLocator.from_dict(child.record_locator))
    (handle.child_workspace / handle.scoped_path / "run.json").unlink()
    (handle.child_workspace / handle.scoped_path / "run.json").mkdir()
    paused = RunRecord(
        run_id=child.run_id,
        session_id=child.session_id,
        status=RunStatus.paused,
        tools=[ToolExecution(tool_call_id="gated", tool_name="shell", requires_confirmation=True)],
    )

    await settle_child_response(
        child,
        paused,
        config=config,
        runtime_paths=paths,
        approval_calls=answered_calls(["gated"], approved=True),
    )
    # The parent's stored snapshot still holds the paused child after the child's failure settled its record.
    parent = RunRecord(
        run_id="parent-run",
        metadata={DELEGATION_STATE_KEY: DelegationState(children=[replace(child)]).to_dict()},
    )
    await finish_child_turn(child, config=config, runtime_paths=paths, status="failed", reason="Child failed")
    await _cancel_delegations(parent, config=config, runtime_paths=paths, reason="Stopped")

    assert DelegationState.from_metadata(parent.metadata).children[0].status == "cancelled"
    events = [json.loads(line) for line in (handle.state_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "approval_decision" in [event["kind"] for event in events]
    assert (events[-1]["kind"], events[-1]["data"]["status"]) == ("delegation_finished", "failed")
