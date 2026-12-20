"""Graph learning follows the acknowledged answer and typed writes of its real reply lifecycle."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING

import nio
import pytest

from mindroom.approval.tool_approval import shutdown_approval_runtime
from mindroom.config.models import ToolConfigEntry
from mindroom.event_journal.approval_calls import CallKey
from mindroom.event_journal.approval_cards import ApprovalDecisionMetadata
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.llm.runs import RunStatus
from mindroom.response_sources import Owned
from mindroom.run_metadata_keys import GRAPH_MEMORY_INPUT_KEY, MATRIX_SOURCE_EVENT_IDS_METADATA_KEY
from tests.approval_continuation_helpers import dispatch_approval
from tests.fakes.scripted_model import answer, calls, tool_call
from tests.journal_helpers import admit_dispatch_event
from tests.response_runner_helpers import _plain_request, _target
from tests.test_graph_memory_turns import _enable_matrix_graph, _turn_worker
from tests.test_knowledge_graph_ingestion import _FakeStore, _pass
from tests.test_reply_endings_characterization import _REQUESTER, _ROOM, _SOURCE, _require_echo_approval, _turn

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.reply_turn.request import ResponseRequest


def _statement_request(text: str) -> ResponseRequest:
    return replace(
        _plain_request(_target()),
        prompt=text,
        original_human_prompts=((_SOURCE, text),),
        matrix_run_metadata={MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [_SOURCE]},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["suppressed", "owed-edit", "redacted"])
async def test_graph_learns_only_after_the_final_answer_is_acknowledged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    delivery: str,
) -> None:
    """A persisted answer alone is not evidence, even across recovery of a final edit."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [answer("Completed answer.")]})
    _enable_matrix_graph(turn)
    turn.hooks.suppress = delivery == "suppressed"
    if delivery != "suppressed":
        turn.homeserver.fail_completed = 1
    request = _statement_request("I work at Orchard")
    assert await turn.runner.generate_response(request) == Owned()
    [run] = turn.agent_runs()
    assert run.status is RunStatus.completed
    assert run.terminal_answer() is not None
    store = _FakeStore()
    worker = _turn_worker(turn, store)
    now = time.time() + 5
    assert await _pass(worker, turn.bot.config, now=now) is (delivery == "suppressed")
    assert not store.episodes
    if delivery == "suppressed":
        assert not await _pass(worker, turn.bot.config, now=now + 10)
        return
    assert (await turn.bot._delivery_gateway.recover_deliveries()).recovered == 1
    final = await turn.final()
    assert final is not None
    assert final.edits_event_id is not None
    assert turn.agent_runs() == [run]
    principal = turn.bot.journal_principal()
    assert await principal.replies.forget_finished(before_ns=time.time_ns()) == 1
    if delivery == "redacted":
        redaction_source = {
            "type": "m.room.redaction",
            "sender": _REQUESTER,
            "event_id": "$redaction",
            "redacts": _SOURCE,
            "origin_server_ts": 10,
            "content": {},
        }
        redaction = nio.RedactionEvent.from_dict(redaction_source)
        await admit_dispatch_event(
            turn.bot._journal_dispatcher,
            turn.bot.client.rooms[_ROOM],
            redaction,
            EventKind.REDACTION,
            EventClass.ACTIONABLE,
        )
    # A restarted worker rechecks the same session update after recovery and after the reply/span rows expired.
    worker = _turn_worker(turn, store)
    assert await _pass(worker, turn.bot.config, now=now + 10)
    expected = [] if delivery == "redacted" else [f"memory_human {_SOURCE}"]
    assert [episode.name for _, episode, _ in store.episodes] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["add", "search"])
async def test_nested_memory_action_only_vetoes_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """Code Mode records the actual write without putting its arguments in the nested tool trace."""
    args = "content='Orchard note'" if action == "add" else "query='Orchard'"
    code = f"tool('memory.memory', action={action!r}, {args})"
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        tools=["code_mode", ToolConfigEntry(name="memory", defer="code_mode")],
        scripts={"default": [calls(tool_call("code_mode", "nested", code=code)), answer("OK.")]},
    )
    _enable_matrix_graph(turn)
    assert await turn.runner.generate_response(_statement_request("I work at Orchard")) == Owned()
    [run] = turn.agent_runs()
    [outer] = run.tools or ()
    assert outer.tool_name == "code_mode"
    assert not outer.is_error
    store = _FakeStore()
    await _pass(_turn_worker(turn, store), turn.bot.config, now=time.time() + 5)
    assert [episode.name for _, episode, _ in store.episodes] == (
        [f"memory_human {_SOURCE}"] if action == "search" else []
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["add", "search"])
async def test_graph_distinguishes_denied_memory_write_from_approved_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """The paused proposal vetoes a write that never ran, but the resumed read still answers the original."""
    args = {"content": "Orchard note"} if action == "add" else {"query": "Orchard"}
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        tools=["memory"],
        scripts={"default": [calls(tool_call("memory", "proposal", action=action, **args)), answer("All set.")]},
    )
    _enable_matrix_graph(turn)
    _require_echo_approval(turn, tool_name="memory")
    store = _FakeStore()
    worker = _turn_worker(turn, store)
    try:
        assert await turn.runner.generate_response(_statement_request("I work at Orchard")) == Owned()
        approvals = turn.bot.journal_principal().approvals
        waiting = await approvals.approval_continuation_for_source(_SOURCE)
        assert waiting is not None
        await _pass(worker, turn.bot.config, now=time.time())
        assert not store.episodes
        await approvals.resolve_approval_call(
            CallKey(waiting.approval_id, waiting.generation, "proposal"),
            requested_status="denied" if action == "add" else "approved",
            reason=None,
            metadata=ApprovalDecisionMetadata(resolved_by=_REQUESTER),
        )
        ready = await approvals.approval_continuation(waiting.approval_id)
        assert ready is not None
        await dispatch_approval(turn.runner.approvals, ready, target=_target())
    finally:
        await shutdown_approval_runtime()
    final = await turn.final()
    assert final is not None
    assert final.acknowledged_event_id is not None
    run = turn.agent_runs()[-1]
    assert run.status is RunStatus.completed
    assert run.terminal_answer() is not None
    assert final.result is not None
    assert final.result.get("answered_run_id") == run.run_id
    claim = (run.metadata or {})[GRAPH_MEMORY_INPUT_KEY]["scope"]
    assert final.result.get("memory_scope") == claim
    candidates = frozenset({(_SOURCE, claim, run.run_id)})
    stamped, waiting = await turn.bot.journal_principal().replies.memory_answers(_ROOM, candidates)
    assert not waiting
    assert stamped == ({(_SOURCE, run.run_id)} if action == "search" else set())
    await _pass(worker, turn.bot.config, now=time.time() + 10)
    assert [episode.name for _, episode, _ in store.episodes] == (
        [f"memory_human {_SOURCE}"] if action == "search" else []
    )
