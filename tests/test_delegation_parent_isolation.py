"""Approval cancellation only touches the retained waits owned by the exact parent run."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from mindroom.constants import subagent_sessions_dir
from mindroom.delegation.recovery import cancel_approval_delegations
from mindroom.delegation.state import DelegationState
from mindroom.response_turn import PausedAttempt
from tests.approval_continuation_helpers import approval_continuation
from tests.delegation_helpers import ScriptedAgents, _runtime_paths, registered_report_tool, respond
from tests.fakes.scripted_model import ScriptedModel, calls, tool_call
from tests.test_delegation_execution import _child_script, _config, _leader_identity, _parent_record


@pytest.mark.asyncio
async def test_cancelling_an_approval_propagates_a_retained_handle_read_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreadable handle is not a missing wait: cancellation must leave the parent pending for retry."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    owner = replace(_leader_identity(), transport_agent_name="leader")
    ScriptedAgents(
        {
            "leader": ScriptedModel([calls(tool_call("run_subagent", "delegate", agent_name="code", task="Report"))]),
            "code": ScriptedModel(_child_script(nested=False, retry=False, siblings=1)),
        },
    ).install(monkeypatch)
    with registered_report_tool():
        paused = await respond(
            "leader",
            "Delegate",
            run_id="parent-run",
            config=config,
            runtime_paths=paths,
            identity=owner,
        )
    assert isinstance(paused, PausedAttempt)
    before = _parent_record(config, paths, owner, paused.run_id)
    state = DelegationState.from_metadata(before.metadata)
    [child] = state.children
    assert state.pending_child_id == child.delegation_id
    assert state.pending_tools
    handle = subagent_sessions_dir(paths) / f"{child.subagent_id}.json"
    saved_handle = handle.read_bytes()
    continuation = approval_continuation(
        run_id=paused.run_id,
        session_id=paused.session_id,
        entity_name="leader",
        execution_identity=owner,
        delegation_storage_bindings=paused.delegation_storage_bindings,
    )
    read_text = Path.read_text

    def fail_handle_read(path: Path, *args: Any, **kwargs: Any) -> str:  # noqa: ANN401
        if path == handle:
            msg = "Cannot read retained handle"
            raise PermissionError(msg)
        return read_text(path, *args, **kwargs)

    with (
        patch.object(Path, "read_text", fail_handle_read),
        pytest.raises(PermissionError, match="Cannot read retained handle"),
    ):
        await cancel_approval_delegations(continuation, config=config, runtime_paths=paths, reason="Cancelled")

    assert _parent_record(config, paths, owner, paused.run_id) == before
    assert handle.read_bytes() == saved_handle
