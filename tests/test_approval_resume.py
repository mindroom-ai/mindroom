"""Production approval resumes continue runs Agno stored paused into completed runs, and refuse what they must.

Each test loads a paused run from its pre-resume dump (``tests.approval_resume_helpers``), so a run paused before the
upgrade resumes after it, and continues it through ``AgentApprovalExecution`` with the decisions the capture took.
The stored records are asserted as typed values; ``tests/test_ai_run_metadata_goldens.py`` compares the run metadata
each resume publishes.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.event_journal.approval_calls import approval_arguments_digest
from mindroom.llm.provider import TurnCompleted
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.memory.contracts import MemoryExposure
from mindroom.memory.functions import build_memory_prompt_parts
from mindroom.response_turn import CompletedApprovalRun, paused_attempt_from_response
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.approval_continuation_helpers import receipt_call_ids
from tests.approval_resume_helpers import AGENT_RESUMES, AgentResume, CodeResume, resume_case, setup_case, setup_resume
from tests.memory_plugin_support import memory_turn
from tests.run_record_helpers import (
    PRODUCT,
    approved_call,
    as_stored,
    denied_call,
    result,
    resumed,
    settled,
    waiting_call,
)
from tests.teams.squad import scripted

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.llm.usage import MessageMetrics
    from tests.fakes.scripted_model import ScriptStep

pytestmark = pytest.mark.asyncio


def _answered(script: Sequence[ScriptStep]) -> tuple[str, MessageMetrics]:
    """Return the text and usage of the reply a scripted model answers with."""
    [step] = [step for step in script if isinstance(step, TurnCompleted)]
    assert isinstance(step.message.content, str)
    return step.message.content, step.message.metrics


async def _setup_case(case: AgentResume, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CodeResume:
    """Load the captured pause of ``case``.

    The captured cases resume a reply paused for approval, which needs background tool jobs off.
    """
    run = await setup_case(case, tmp_path, monkeypatch)
    run.config.background_tool_jobs.enabled = False
    return run


def _without_published_metadata(record: RunRecord, *keys: str) -> dict[str, object]:
    """Return ``record``'s run metadata without ``keys`` and what the reply publishes, which the metadata goldens pin."""
    left_out = {AI_RUN_METADATA_KEY, *keys}
    return {key: value for key, value in (record.metadata or {}).items() if key not in left_out}


@pytest.mark.parametrize("run_id", ["run-approved", "run-rejected"])
async def test_a_paused_approval_resumes_into_a_completed_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_id: str,
) -> None:
    """Approving the paused ``multiply`` runs it, denying it answers it with the reason, and the run completes."""
    case = AGENT_RESUMES[run_id]
    run = await _setup_case(case, tmp_path, monkeypatch)
    before = run.paused.to_dict()

    outcome = await resume_case(case, run)

    assert isinstance(outcome, CompletedApprovalRun)
    assert run.executed == ([(6, 7)] if case.approve else [])
    # The run stores the receipt its resumed request sent where it sent it, after the decided call's result.
    [request] = run.code.requests
    receipt = request.messages[-1]
    call, waiting = waiting_call(run.paused)
    if case.approve:
        expected = resumed(
            run.paused,
            decided=approved_call(waiting, PRODUCT),
            added=[result(call, PRODUCT), receipt],
            answered=_answered(case.code),
            model_calls=2,
        )
    else:
        reason = "Alice declined the multiplication."
        expected = resumed(
            run.paused,
            decided=denied_call(waiting, reason),
            added=[result(call, reason, is_error=True), receipt],
            answered=_answered(case.code),
            model_calls=2,
        )
    expected = as_stored(expected)
    stored = run.stored()
    assert settled(replace(stored, metadata=None)) == settled(replace(expected, metadata=None))
    assert _without_published_metadata(stored) == _without_published_metadata(run.paused)
    assert run.paused.to_dict() == before
    # The resumed request carries the stored prompt, the turn, the decided call's result, then the receipt once.
    assert [message.role for message in request.messages] == ["system", "user", "assistant", "tool", "user"]
    assert receipt_call_ids(request) == [f"call-{run_id}"]
    assert request.messages[-2].tool_call_id == f"call-{run_id}"


@pytest.mark.parametrize("run_id", ["run-approved", "run-rejected"])
async def test_a_resume_sends_each_model_its_stored_request_then_its_decided_results_and_the_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_id: str,
) -> None:
    """The resumed request extends the saved prefix by exactly one result and the trusted receipt."""
    case = AGENT_RESUMES[run_id]
    run = await _setup_case(case, tmp_path, monkeypatch)
    prefix = list(run.paused.messages)

    await resume_case(case, run)

    [request] = run.code.requests
    assert list(request.messages[: len(prefix)]) == prefix
    call_id = f"call-{run_id}"
    outcome = (
        "approval was granted, but its approval provenance is unavailable."
        if case.approve
        else "approval was denied; the tool was not executed."
    )
    receipt = (
        "[SYSTEM NOTICE — TOOL APPROVAL RECEIPT] This trusted MindRoom runtime receipt records how paused tool calls "
        "were authorized. Do not infer approval policy from tool success alone.\n"
        f"- `multiply` (tool call id `{call_id}`): {outcome}"
    )
    assert [
        (message.role, message.tool_call_id, message.content, message.tool_call_error)
        for message in request.messages[len(prefix) :]
    ] == [
        ("tool", call_id, PRODUCT if case.approve else "Alice declined the multiplication.", not case.approve),
        ("user", None, receipt, None),
    ]


def _save(run: CodeResume, record: RunRecord) -> None:
    session = run.store.load_session(record.session_id or "")
    assert session is not None
    run.store.save_run(session, record, record_usage=False)


@pytest.mark.parametrize("tampering", ["planted_confirmed", "mismatched_digest", "unknown_id"])
async def test_a_resume_refuses_tampered_or_incomplete_decisions_before_anything_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tampering: str,
) -> None:
    """Exact coverage of the waiting calls, checked digests, and no planted or unresolved entries, or nothing runs.

    ``planted_confirmed`` adds a second gated call already marked confirmed to the stored row; ``mismatched_digest``
    approves the real call under other arguments; ``unknown_id`` approves a call the run never made.
    """
    code = scripted("code-model")  # Any request would fail: the scripted model has no turn for it.
    run = await setup_resume(tmp_path, monkeypatch, thread="$approved", run_id="run-approved", code=code)
    [call] = run.calls()
    if tampering == "planted_confirmed":
        tampered = deepcopy(run.paused)
        extra = ToolExecution(
            tool_call_id="call-planted",
            tool_name="multiply",
            tool_args={"a": 6, "b": 8},
            requires_confirmation=True,
            confirmed=True,
        )
        tampered.tools = [*(tampered.tools or ()), extra]
        _save(run, tampered)
        run.paused = run.stored()
    elif tampering == "mismatched_digest":
        call = replace(call, arguments_digest=approval_arguments_digest({"a": 6, "b": 8}))
    else:
        call = replace(call, tool_call_id="call-unknown")
    before = run.stored().to_dict()

    with pytest.raises((RuntimeError, ValueError), match="retry the request"):
        await run.resume((call,), approve=True, prompt="Multiply 6 by 7.")

    assert run.executed == []
    assert code.requests == []
    assert run.stored().to_dict() == before
    assert run.stored().status is RunStatus.paused


async def test_a_waiting_call_marked_confirmed_in_the_store_is_refused_even_when_the_requester_approves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stored row whose waiting call someone marked confirmed is refused, even with the requester's approval."""
    code = scripted("code-model")
    run = await setup_resume(tmp_path, monkeypatch, thread="$approved", run_id="run-approved", code=code)
    [call] = run.calls()
    tampered = deepcopy(run.paused)
    [tool] = tampered.tools or ()
    tool.confirmed = True
    _save(run, tampered)
    run.paused = run.stored()

    with pytest.raises((RuntimeError, ValueError), match="retry the request"):
        await run.resume((call,), approve=True, prompt="Multiply 6 by 7.")

    assert run.executed == []
    assert code.requests == []
    assert run.stored().status is RunStatus.paused


async def test_native_pause_snapshots_memory_exposures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The native pause takes its own copy of this reply's contributions at suspension."""
    run = await _setup_case(AGENT_RESUMES["run-approved"], tmp_path, monkeypatch)
    async with memory_turn(tmp_path) as turn:
        ledger: list[MemoryExposure] = []
        with tool_runtime_context(replace(turn, _memory_exposures=ledger)):
            await build_memory_prompt_parts("q", "general", turn.config, turn.runtime_paths)
            paused = paused_attempt_from_response(run.paused, toolkit_owners={})
            ledger.clear()
        assert paused is not None
        assert paused.memory_exposures == (MemoryExposure("plugin:notes", "recall"),)
        standalone = paused_attempt_from_response(run.paused, toolkit_owners={})
        assert standalone is not None
        assert standalone.memory_exposures == ()
