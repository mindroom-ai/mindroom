"""Graph learning follows the acknowledged answer and typed writes of its real reply lifecycle."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import TYPE_CHECKING

import nio
import pytest

from mindroom.agent_loop.tools import MAX_CONSECUTIVE_TOOL_FAILURES
from mindroom.approval.tool_approval import shutdown_approval_runtime
from mindroom.config.models import ToolConfigEntry
from mindroom.event_journal.approval_calls import CallKey
from mindroom.event_journal.approval_cards import ApprovalDecisionMetadata
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import EVENT_TOOL_BEFORE_BATCH, EVENT_TOOL_BEFORE_CALL
from mindroom.llm.runs import RunStatus
from mindroom.response_sources import Owned
from mindroom.run_metadata_keys import GRAPH_MEMORY_INPUT_KEY, MATRIX_SOURCE_EVENT_IDS_METADATA_KEY
from tests.approval_continuation_helpers import dispatch_approval
from tests.fakes.scripted_model import answer, calls, raw_tool_call, tool_call
from tests.journal_helpers import admit_dispatch_event
from tests.response_runner_helpers import _plain_request, _target
from tests.support.plugins import publish_hook_plugin
from tests.support.turn_inputs import drain_coalescing
from tests.test_graph_memory_turns import _enable_matrix_graph, _text, _turn_worker
from tests.test_knowledge_graph_ingestion import _FakeStore, _pass
from tests.test_reply_endings_characterization import (
    _REQUESTER,
    _ROOM,
    _SOURCE,
    _dispatch_room_message,
    _require_echo_approval,
    _Turn,
    _turn,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.hooks.context import ToolBeforeBatchContext, ToolBeforeCallContext
    from mindroom.knowledge_graph.scope import GraphScope
    from mindroom.knowledge_graph.store import EpisodeInput
    from mindroom.knowledge_graph.usage import UsageTarget
    from mindroom.reply_turn.request import ResponseRequest


def _statement_request(text: str) -> ResponseRequest:
    return replace(
        _plain_request(_target()),
        prompt=text,
        original_human_prompts=((_SOURCE, text),),
        matrix_run_metadata={MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [_SOURCE]},
    )


async def _redact(turn: _Turn, source: str) -> None:
    redaction = nio.RedactionEvent.from_dict(
        {
            "type": "m.room.redaction",
            "sender": _REQUESTER,
            "event_id": "$redaction",
            "redacts": source,
            "origin_server_ts": 10,
            "content": {},
        },
    )
    await admit_dispatch_event(
        turn.bot._journal_dispatcher,
        turn.bot.client.rooms[_ROOM],
        redaction,
        EventKind.REDACTION,
        EventClass.ACTIONABLE,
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
        await _redact(turn, _SOURCE)
    # A restarted worker rechecks the same session update after recovery and after the reply/span rows expired.
    worker = _turn_worker(turn, store)
    assert await _pass(worker, turn.bot.config, now=now + 10)
    expected = [] if delivery == "redacted" else [f"memory_human {_SOURCE}"]
    assert [episode.name for _, episode, _ in store.episodes] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("during", ["extraction", "ack", "unavailable"])
async def test_graph_rechecks_redactions_at_each_handoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    during: str,
) -> None:
    """A change after rendering can stop submission, including later sources not themselves redacted."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={"default": [answer("First."), answer("Second."), answer("Third.")]},
    )
    _enable_matrix_graph(turn)
    for ts, (event_id, text) in enumerate(
        [
            (_SOURCE, "I work at Orchard"),
            ("$second", "I work with Bob"),
            ("$third", "I lead Project Atlas"),
        ],
        2,
    ):
        await _dispatch_room_message(turn, event_id, ts, _text(turn, text, thread=_SOURCE if ts > 2 else None))
        await drain_coalescing(turn.bot)
    assert turn.homeserver.bodies[-1] == "Third."

    started, release = asyncio.Event(), asyncio.Event()

    class SlowStore(_FakeStore):
        async def add_episode(self, scope: GraphScope, episode: EpisodeInput, usage: UsageTarget) -> None:
            await super().add_episode(scope, episode, usage)
            if episode.name == f"memory_human {_SOURCE}" and during != "ack":
                started.set()
                await release.wait()

    store = SlowStore()
    worker = _turn_worker(turn, store)
    if during == "ack":
        original = worker.memory_answers
        assert original is not None

        async def slow_ack(
            agent: str,
            room: str,
            candidates: frozenset[tuple[str, str, str]],
        ) -> tuple[set[tuple[str, str]], set[str]] | None:
            result = await original(agent, room, candidates)
            started.set()
            await release.wait()
            return result

        monkeypatch.setattr(worker, "memory_answers", slow_ack)

    now = time.time() + 5
    async with asyncio.TaskGroup() as group:
        group.create_task(_pass(worker, turn.bot.config, now=now))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            if during == "unavailable":

                async def unavailable(*_args: object) -> None:
                    return None

                monkeypatch.setattr(worker, "redacted_event_ids", unavailable)
            else:
                await _redact(turn, _SOURCE if during == "ack" else "$second")
        finally:
            release.set()
    expected = [] if during == "ack" else [f"memory_human {_SOURCE}"]
    assert [episode.name for _, episode, _ in store.episodes] == expected
    worker = _turn_worker(turn, store)
    assert not await _pass(worker, turn.bot.config, now=now + 1)
    if during == "unavailable":
        assert await _pass(worker, turn.bot.config, now=now + 60)
        expected += ["memory_human $second", "memory_human $third"]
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
@pytest.mark.parametrize(
    ("refusal", "action"),
    [
        *(
            (refusal, action)
            for refusal in ("native-batch", "native-call", "nested-call", "limit", "breaker")
            for action in ("add", "search")
        ),
        ("native-batch", "update"),
        ("nested-call", "delete"),
    ],
)
async def test_graph_honors_memory_write_refused_before_tool_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    refusal: str,
) -> None:
    """A declined write is still a save proposal; declining a read does not veto the source."""
    reason = "Memory is unavailable for this request."

    @hook(EVENT_TOOL_BEFORE_BATCH)
    async def before_batch(ctx: ToolBeforeBatchContext) -> None:
        for call in ctx.calls:
            if call.tool_name == "memory":
                call.decline(reason)

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before_call(ctx: ToolBeforeCallContext) -> None:
        if ctx.tool_name == "memory":
            ctx.decline(reason)

    args = {
        "add": {"content": "I work at Orchard"},
        "update": {"memory_id": "orchard", "content": "I work at Orchard"},
        "delete": {"memory_id": "orchard"},
        "search": {"query": "Orchard"},
    }[action]
    proposal = tool_call("memory", "proposal", action=action, **args)
    tools: list[str | ToolConfigEntry] = ["memory"]
    prior = []
    batch = calls(proposal)
    detail = reason
    if refusal == "nested-call":
        tools = ["code_mode", ToolConfigEntry(name="memory", defer="code_mode")]
        code = f"tool('memory.memory', action={action!r}, **{args!r})"
        batch = calls(tool_call("code_mode", "proposal", code=code))
    elif refusal == "limit":
        tools.append("calculator")
        batch = calls(tool_call("calculate", "first", action="multiply", a=2, b=3), proposal)
        detail = "Tool call limit reached"
    elif refusal == "breaker":
        prior = [
            calls(tool_call("memory", f"read-{i}", action="search", query="Orchard"))
            for i in range(MAX_CONSECUTIVE_TOOL_FAILURES)
        ]
        detail = "with no success in between, so this call was not executed"
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        tools=tools,
        scripts={"default": [*prior, batch, answer("I didn't save anything.")]},
    )
    _enable_matrix_graph(turn)
    if refusal == "limit":
        turn.bot.config.agents["general"].max_tool_calls_per_turn = 1
    hooks = [before_batch] if refusal == "native-batch" else [before_call]
    turn.bot.orchestrator.hook_registry_state.registry = publish_hook_plugin(
        turn.bot.config,
        turn.bot.runtime_paths,
        "decline-memory",
        hooks,
    ).hooks

    request = _statement_request("Please keep this for later: I work at Orchard")
    assert await turn.runner.generate_response(request) == Owned()
    [run] = turn.agent_runs()
    result = next(message for message in run.messages if message.role == "tool" and message.tool_call_id == "proposal")
    assert detail in result.get_content_string()
    assert run.terminal_answer() == "I didn't save anything."
    final = await turn.final()
    assert final is not None
    assert final.acknowledged_event_id is not None

    store = _FakeStore()
    assert await _pass(_turn_worker(turn, store), turn.bot.config, now=time.time() + 5)
    assert [episode.name for _, episode, _ in store.episodes] == (
        [f"memory_human {_SOURCE}"] if action == "search" else []
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["tool", "batch"])
@pytest.mark.parametrize("refusal", ["budget", "breaker"])
@pytest.mark.parametrize("action", ["add", "search"])
async def test_graph_observes_fresh_code_mode_submissions_before_nested_refusal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    refusal: str,
    action: str,
) -> None:
    """The outer call can spend the turn budget, or the nested tool can be broken; neither hides a write."""
    args = {"action": action, **({"content": "Orchard"} if action == "add" else {"query": "Orchard"})}
    nested = f"tool('memory.memory', **{args!r})"
    if route == "batch":
        read = "('memory.memory', {'action': 'list'}), " if refusal == "budget" else ""
        nested = f"batch([{read}('memory', 'memory', {args!r})], max_concurrent=1)"
    prior = (
        [
            calls(tool_call("memory", f"read-{i}", action="search", query="Orchard"))
            for i in range(MAX_CONSECUTIVE_TOOL_FAILURES)
        ]
        if refusal == "breaker"
        else []
    )
    memory_tool = "memory" if refusal == "breaker" else ToolConfigEntry(name="memory", defer="code_mode")
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        tools=["code_mode", memory_tool],
        scripts={"default": [*prior, calls(tool_call("code_mode", "proposal", code=nested)), answer("Not saved.")]},
    )
    _enable_matrix_graph(turn)
    if refusal == "budget":
        turn.bot.config.agents["general"].max_tool_calls_per_turn = 1
    else:

        @hook(EVENT_TOOL_BEFORE_CALL)
        async def fail_read(ctx: ToolBeforeCallContext) -> None:
            if ctx.tool_name == "memory":
                ctx.decline("Memory is unavailable for this request.")

        turn.bot.orchestrator.hook_registry_state.registry = publish_hook_plugin(
            turn.bot.config,
            turn.bot.runtime_paths,
            "decline-memory",
            [fail_read],
        ).hooks
    assert await turn.runner.generate_response(_statement_request("I work at Orchard")) == Owned()
    [run] = turn.agent_runs()
    result = next(message.get_content_string() for message in run.messages if message.tool_call_id == "proposal")
    detail = "Tool call limit reached" if refusal == "budget" else "This tool is not available to Code Mode"
    assert detail in result
    assert run.terminal_answer() == "Not saved."

    store = _FakeStore()
    assert await _pass(_turn_worker(turn, store), turn.bot.config, now=time.time() + 5)
    assert [episode.name for _, episode, _ in store.episodes] == (
        [f"memory_human {_SOURCE}"] if action == "search" else []
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind",
    ["unknown", "undecodable", "wrong-type", "nested-wrong-type", "nested-missing-binding", "nested-oversized"],
)
async def test_graph_ignores_a_memory_call_without_a_valid_offered_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    """A write-looking payload is not a typed proposal when the call is unknown or malformed."""
    proposal = tool_call("memory", "proposal", action="add", content=42 if kind == "wrong-type" else "Orchard")
    tools: list[str | ToolConfigEntry] = [] if kind == "unknown" else ["memory"]
    if kind == "undecodable":
        proposal = raw_tool_call("memory", "proposal", '{"action":"add","content":')
    elif kind.startswith("nested-"):
        tools = ["code_mode"]
        if kind != "nested-missing-binding":
            tools.append(ToolConfigEntry(name="memory", defer="code_mode"))
        code = {
            "nested-wrong-type": "tool('memory.memory', action='add', content=42)",
            "nested-missing-binding": "tool('memory.memory', action='add', content='Orchard')",
            "nested-oversized": "batch([('memory.memory', {'action': 'add', 'content': 'Orchard'})] * 65)",
        }[kind]
        proposal = tool_call("code_mode", "proposal", code=code)
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        tools=tools,
        scripts={"default": [calls(proposal), answer("Not saved.")]},
    )
    _enable_matrix_graph(turn)
    assert await turn.runner.generate_response(_statement_request("I work at Orchard")) == Owned()
    final = await turn.final()
    assert final is not None
    assert final.acknowledged_event_id is not None
    store = _FakeStore()
    assert await _pass(_turn_worker(turn, store), turn.bot.config, now=time.time() + 5)
    assert [episode.name for _, episode, _ in store.episodes] == [f"memory_human {_SOURCE}"]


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
