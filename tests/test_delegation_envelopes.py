"""Subagent lifecycle regressions through the actual MindRoom response envelope."""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mindroom import ai
from mindroom.config.agent import AgentConfig
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation import sessions
from mindroom.delegation.lifecycle import note_child_run_id
from mindroom.delegation.records import DelegationRecordOwner
from mindroom.durable_write import write_json_file_durable
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from tests.delegation_helpers import (
    ScriptedAgents,
    _delegate_runtime_context,
    _runtime_paths,
    default_delegation_executor,
    native_delegation_config,
)
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.identity_helpers import entity_ids
from tests.test_delegation_audit import _child
from tests.test_delegation_direct_audit import _identity, _only_run

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.delegation.records import DelegationMetadata, DelegationRecordHandle
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


def _leader_and_child() -> Config:
    return native_delegation_config(
        agents={
            "leader": AgentConfig(display_name="Leader", delegate_to=["child"]),
            "child": AgentConfig(display_name="Child"),
        },
    )


@pytest.mark.asyncio
async def test_direct_subagent_success_keeps_real_terminal_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real child envelope must complete its audit with its actual final response."""
    config = _leader_and_child()
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    ScriptedAgents({"child": ScriptedModel([answer("Child completed the work.")])}).install(monkeypatch)
    identity = _identity()
    toolkit = DelegateTools(
        "leader",
        paths,
        config,
        agent_workspace_root_path(paths.storage_root, "leader"),
        execution_identity=identity,
        delegation_executor=default_delegation_executor(),
    )

    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
        result = await toolkit.run_subagent(agent_name="child", task="Do the work")

    assert "Child completed the work." in result
    run = _only_run(tmp_path)
    assert run["status"] == "completed"
    assert run["output"] == "Child completed the work."
    assert run["error"] is None
    receipts = list(tmp_path.glob("agents/leader/workspace/.mindroom/delegation_receipts/*/*.json"))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text())
    assert receipt["status"] == "completed"
    assert receipt["subagent_id"] == run["subagent_id"]
    assert f"Subagent ID: {run['subagent_id']}" in result


def _gate_attempt_write(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail: bool = False,
) -> tuple[asyncio.Event, threading.Event, threading.Event]:
    entered, release, finished = asyncio.Event(), threading.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def write(path: Path, payload: object, *, strict_atomic_replace: bool) -> None:
        # Skip the initial reservation; gate the first update to the retained turn.
        gated = path.exists() and not finished.is_set()
        try:
            if gated:
                loop.call_soon_threadsafe(entered.set)
                if not release.wait(5):
                    msg = "Attempt write was not released by the event loop"
                    raise TimeoutError(msg)
                if fail:
                    msg = "Attempt publication failed"
                    raise OSError(msg)
            write_json_file_durable(path, payload, strict_atomic_replace=strict_atomic_replace)
        finally:
            if gated:
                finished.set()

    monkeypatch.setattr(sessions, "write_json_file_durable", write)
    return entered, release, finished


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True], ids=["success", "failure"])
async def test_child_waits_for_publication_without_blocking_the_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail: bool,
) -> None:
    """The loop can run while durable IO is held, but the agent attempt cannot start."""
    config = _leader_and_child()
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    ScriptedAgents({"child": ScriptedModel([answer("Child completed the work.")])}).install(monkeypatch)
    identity = _identity()
    toolkit = DelegateTools(
        "leader",
        paths,
        config,
        agent_workspace_root_path(paths.storage_root, "leader"),
        execution_identity=identity,
        delegation_executor=default_delegation_executor(),
    )
    start = Mock(wraps=ai._start_agent_run)
    monkeypatch.setattr(ai, "_start_agent_run", start)
    entered, release, finished = _gate_attempt_write(monkeypatch, fail=fail)

    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
        task = asyncio.create_task(toolkit.run_subagent(agent_name="child", task="Inspect"))
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            assert not finished.is_set(), "The event loop was blocked until the gated write timed out"
            start.assert_not_called()
        finally:
            release.set()
            await task

    assert start.call_count == (0 if fail else 1)
    run = _only_run(tmp_path)
    assert run["status"] == ("failed" if fail else "completed")


@pytest.mark.asyncio
async def test_cancelling_child_publication_drains_the_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancellation cannot escape the publication await while the accepted write is still pending."""
    paths = _runtime_paths(tmp_path)
    child = _child()
    await sessions.reserve_subagent_turn(child, owner=_identity(), runtime_paths=paths)
    entered, release, _finished = _gate_attempt_write(monkeypatch)
    task = asyncio.create_task(note_child_run_id(child, "new-attempt", paths, model_name="new-model"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=10)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)

    assert task.cancelled()
    retained = await sessions.load_retained_subagent_turn(child, paths)
    assert retained is not None
    assert (retained.run_id, retained.model_name) == ("new-attempt", "new-model")
    assert retained.requested_model_name == "new-model"


@pytest.mark.asyncio
async def test_cancel_during_audit_creation_settles_record_and_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a durable startup write cannot strand an audit without its locator."""
    config = _leader_and_child()
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    identity = _identity()
    created = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    original_start = DelegationRecordOwner._start

    def delayed_start(
        owner: DelegationRecordOwner,
        metadata: DelegationMetadata,
        *,
        caller_execution_identity: ToolExecutionIdentity | None,
        child_execution_identity: ToolExecutionIdentity | None,
        delegation_id: str | None,
    ) -> DelegationRecordHandle:
        handle = original_start(
            owner,
            metadata,
            caller_execution_identity=caller_execution_identity,
            child_execution_identity=child_execution_identity,
            delegation_id=delegation_id,
        )
        loop.call_soon_threadsafe(created.set)
        if not release.wait(10):
            msg = "Audit creation was not released by the test"
            raise TimeoutError(msg)
        return handle

    async def unused_child(*_args: object, **_kwargs: object) -> str:
        pytest.fail("The child must not start before its audit exists")

    monkeypatch.setattr(DelegationRecordOwner, "_start", delayed_start)
    toolkit = DelegateTools(
        "leader",
        paths,
        config,
        agent_workspace_root_path(paths.storage_root, "leader"),
        execution_identity=identity,
        delegation_executor=replace(default_delegation_executor(), run_direct_child=unused_child),
    )
    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
        task = asyncio.create_task(toolkit.run_subagent(agent_name="child", task="Inspect"))
        try:
            await asyncio.wait_for(created.wait(), timeout=10)
            task.cancel()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    run = _only_run(tmp_path)
    assert run["status"] == "cancelled"
    receipts = list(tmp_path.glob("agents/leader/workspace/.mindroom/delegation_receipts/*/*.json"))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text())["status"] == "cancelled"
    handle_path = next((paths.storage_root / "subagent_sessions").glob("*.json"))
    child_payload = json.loads(handle_path.read_text())["child"]
    assert child_payload["status"] == "cancelled"
    assert child_payload["record_locator"]
