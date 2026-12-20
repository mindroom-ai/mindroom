"""Workflow session fork coverage for native provider history."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.llm.message_meta import UNSET, InvalidStamp
from mindroom.llm.provider import NativeCompactionReplay, TurnCompleted
from mindroom.native_compaction import (
    AFTER_CHECKPOINT_KEY,
    after_checkpoint_state,
    native_checkpoint_state,
    native_compaction_route,
    replay_basis,
)
from mindroom.workflow_runs.store import WorkflowRunStoreError
from tests.fakes.scripted_model import answer, calls, tool_call
from tests.workflow_fork_helpers import ask, assert_tool_history, fork
from tests.workflow_fork_helpers import stack as stack  # noqa: PLC0414 - pytest registers the imported fixture

if TYPE_CHECKING:
    from typing import Any

    from mindroom.llm.message_meta import Unset
    from tests.workflow_helpers import WorkflowStack


def _native_stamp(
    provenance: str,
    native: NativeCompactionReplay,
    checkpoint: dict[str, Any],
) -> dict[str, Any] | InvalidStamp | Unset | None:
    if provenance == "after":
        return UNSET
    if provenance == "disabled":
        return native_checkpoint_state([], None)
    if provenance == "invalid-stamp":
        return InvalidStamp("unexpected")
    state = native_checkpoint_state(
        [checkpoint] if provenance == "checkpoint" else [],
        native,
        checkpoint_prefix=provenance == "dependent",
    )
    assert state is not None
    match provenance:
        case "missing-prefix":
            del state["checkpoint_prefix"]
        case "empty-items":
            state["items"] = []
        case "ambiguous-basis":
            state["basis"] = ""
        case "invalid-threshold":
            state["threshold"] = True
    return state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provenance",
    [
        "route-only",
        "disabled",
        "checkpoint",
        "dependent",
        "after",
        "missing-prefix",
        "invalid-stamp",
        "empty-items",
        "ambiguous-basis",
        "invalid-threshold",
    ],
)
async def test_fork_validates_native_compaction_provenance(stack: WorkflowStack, provenance: str) -> None:
    """A Responses tool turn without a checkpoint can be replayed, but native continuation state cannot."""
    sentinel = "invented-indigo-0462"
    stack.counting_tool.answers.append(sentinel)
    call = tool_call("answer", "original-call")
    route = native_compaction_route(
        provider="OpenAI Responses",
        model_id="test-model",
        endpoint="https://provider.example.test/v1",
        history_generation="",
    )
    basis = replay_basis(None, [])
    native = NativeCompactionReplay(route=route, threshold=50_000, basis=basis)
    checkpoint = {"type": "compaction", "id": "cmp_test", "encrypted_content": "synthetic"}
    state = _native_stamp(provenance, native, checkpoint)
    steps = [calls(call), answer("Done investigating")]
    for step in steps:
        completed_step = step[-1]
        assert isinstance(completed_step, TurnCompleted)
        message = completed_step.message
        message.meta = replace(message.meta, native_compaction=state)
        if provenance == "after" and step is steps[-1]:
            message.provider_data = {AFTER_CHECKPOINT_KEY: after_checkpoint_state(route, basis, [checkpoint])}
    model = stack.child_script(*steps, answer("Branch finding"))
    await stack.result("@0", "session", {"name": "root"})
    assert await stack.result("@1", "turn", ask("@0", 1, "Investigate")) == "Done investigating"
    if provenance not in {"route-only", "disabled"}:
        with pytest.raises(WorkflowRunStoreError, match="exact session history is unavailable"):
            await stack.result("@2", "session", fork("@0", 1, "branch"))
        assert len(model.requests) == 2
    else:
        await stack.result("@2", "session", fork("@0", 1, "branch"))
        await stack.result("@3", "turn", ask("@2", 1, "Branch question"))
        assert_tool_history(model.requests[-1], call, sentinel, "Branch question")
        assert all(
            m.meta.native_compaction is UNSET and AFTER_CHECKPOINT_KEY not in (m.provider_data or {})
            for m in model.requests[-1].messages
            if m.role == "assistant"
        )
    assert stack.counting_tool.calls == 1
