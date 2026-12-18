"""Graph memory admission and transient recall through real Matrix turns."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom.approval.tool_approval import shutdown_approval_runtime
from mindroom.coalescing.batch import requester_coalescing_key
from mindroom.config.agent import AgentPrivateConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.knowledge_graph import KnowledgeGraphConfig
from mindroom.config.models import ModelConfig, ToolConfigEntry
from mindroom.config.plugin import PluginEntryConfig
from mindroom.event_journal.approval_calls import CallKey
from mindroom.event_journal.approval_cards import ApprovalDecisionMetadata
from mindroom.knowledge_graph import store as graph_store_module
from mindroom.knowledge_graph.clients import MindRoomLLMClient
from mindroom.knowledge_graph.ingestion import KnowledgeGraphIngestionWorker
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.knowledge_graph.store import GraphitiStore, set_knowledge_graph_store
from mindroom.llm.provider import TurnCompleted
from mindroom.llm.runs import RunStatus
from mindroom.matrix.thread_history_result import ThreadHistoryResult
from mindroom.memory.functions import (
    add_agent_memory,
    delete_agent_memory,
    get_agent_memory,
    list_all_agent_memories,
    search_agent_memories,
)
from mindroom.tool_system.plugins import prepare_plugins, publish_plugins
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from tests.access_schema_support import with_responder_access
from tests.approval_continuation_helpers import dispatch_approval
from tests.fakes.scripted_model import Await, answer, calls, tool_call
from tests.providers.anthropic_family_support import isolated_provider_environment, route_provider, sse_reply
from tests.providers.golden_support import Wire
from tests.response_runner_helpers import _target
from tests.scripted_agent_helpers import stored_runs
from tests.support.turn_inputs import drain_coalescing
from tests.support.turn_mocks import install_model_providers
from tests.test_graph_memory_provider import _extraction_result
from tests.test_knowledge_graph_ingestion import _FakeStore, _no_redactions, _pass, _worker
from tests.test_knowledge_graph_store import _HashEmbedder
from tests.test_reply_endings_characterization import (
    _REQUESTER,
    _ROOM,
    _SOURCE,
    _dispatch_room_message,
    _require_echo_approval,
    _turn,
)
from tests.test_response_payload_preparation import _held, _preparation, _request

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.messages import Message
    from tests.test_reply_endings_characterization import _Turn


def _enable_matrix_graph(turn: _Turn, *, private: bool = False) -> None:
    config = turn.bot.config
    config.knowledge_graph = KnowledgeGraphConfig(model="default", ingest={"idle_seconds": 1})
    agent = config.agents["general"]
    agent.memory_backend = "graph"
    if private:
        agent.private = AgentPrivateConfig(per="user")
    assert turn.bot.client is not None
    room = turn.bot.client.rooms[_ROOM]
    room.add_member(_REQUESTER, "Alice", None)
    room.add_member(turn.bot.matrix_id.full_id, "General", None)


def _text(turn: _Turn, body: str, *, thread: str | None = None) -> dict[str, object]:
    content: dict[str, object] = {
        "msgtype": "m.text",
        "body": body,
        "m.mentions": {"user_ids": [turn.bot.matrix_id.full_id]},
    }
    if thread is not None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread, "m.in_reply_to": {"event_id": thread}}
    return content


@pytest.mark.asyncio
async def test_new_private_instance_learns_turn_completed_before_first_poll(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first worker after a restart learns an already admitted private original once."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, seed_source=False, scripts={"default": [answer("OK")]})
    _enable_matrix_graph(turn, private=True)
    await _dispatch_room_message(turn, _SOURCE, 2, _text(turn, "I mentor at Orchard"))
    await drain_coalescing(turn.bot)
    assert turn.homeserver.bodies[-1] == "OK"
    config, paths = turn.bot.config, turn.bot.runtime_paths
    assert not (paths.storage_root / "knowledge_graph" / "ingestion").exists()
    store = _FakeStore()
    now = time.time() + 5
    assert await _pass(_worker(config, paths, store), config, now=now)
    [(graph, episode, usage)] = store.episodes
    identity = build_requester_execution_identity(agent_name="general", runtime_paths=paths, requester_id=_REQUESTER)
    assert graph == graph_scope("general", config, paths, identity).graph_name
    assert usage.requester_id == _REQUESTER
    assert episode.name == f"memory_human {_SOURCE}"
    assert "I mentor at Orchard" in episode.body
    assert not await _pass(_worker(config, paths, store), config, now=now + 5)


@pytest.mark.asyncio
async def test_graph_ignores_a_queued_edit_but_learns_its_untouched_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pending replacement has the original event ID even though the model reads the revised body."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, seed_source=False, scripts={"default": [answer("OK")]})
    _enable_matrix_graph(turn)
    monkeypatch.setattr(turn.bot._turn_ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))
    await _dispatch_room_message(turn, "$first", 2, _text(turn, "I work at Orchard", thread=_SOURCE))
    key = requester_coalescing_key(_ROOM, _SOURCE, _REQUESTER)
    async with asyncio.timeout(5):
        while not turn.bot._coalescing_gate._queued_pending_events(key):  # noqa: ASYNC110
            await asyncio.sleep(0.001)
    await _dispatch_room_message(
        turn,
        "$edit",
        3,
        {
            **_text(turn, "* I work abroad"),
            "m.new_content": _text(turn, "I work abroad"),
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$first"},
        },
    )
    await _dispatch_room_message(turn, "$sibling", 4, _text(turn, "I play the flute", thread=_SOURCE))
    await drain_coalescing(turn.bot)
    [request] = turn.models["default"].requests
    assert "I work abroad" in request.messages[-1].get_content_string()
    config = turn.bot.config
    store = _FakeStore()
    assert await _pass(_worker(config, turn.bot.runtime_paths, store), config, now=time.time() + 5)
    assert [episode.name for _, episode, _ in store.episodes] == ["memory_human $sibling"]


@pytest.mark.asyncio
async def test_graph_ignores_the_candidate_superseded_by_locked_route_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The locked route resolver must not let an earlier version of the admitted input become evidence."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [answer("OK")]})
    _enable_matrix_graph(turn)
    target = _target(thread_id="$thread")
    candidate = "I work at Orchard"
    preparation = replace(_preparation(target, prompt=candidate), human_route=True)
    source = _held("$first", "I work abroad", revision="$edit")
    request = replace(
        _request(target, preparation, thread_history=[], prompt_source_event_ids=("$first",)),
        original_human_prompts=(("$first", candidate),),
    )
    monkeypatch.setattr(
        turn.runner.deps.resolver,
        "fetch_thread_history",
        AsyncMock(return_value=ThreadHistoryResult([source], is_full_history=True)),
    )
    await turn.runner.generate_response(request)
    [sent] = turn.models["default"].requests
    assert source.body in sent.messages[-1].get_content_string()
    config = turn.bot.config
    store = _FakeStore()
    assert await _pass(_worker(config, turn.bot.runtime_paths, store), config, now=time.time() + 5)
    assert not store.episodes


@pytest.mark.asyncio
@pytest.mark.parametrize("coalesced", [False, True], ids=["separate-turns", "same-batch"])
async def test_deferred_statement_is_learned_after_explicit_save_and_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    coalesced: bool,
) -> None:
    """The idle worker learns the earlier assertion and a batch sibling, but not the save or forget command."""
    saved = "Alice works at Orchard"
    sibling = "Alice mentors at Orchard"
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=["memory"],
        show_tool_calls=False,
        scripts={
            "default": [
                *([] if coalesced else [answer("OK")]),
                calls(tool_call("memory", "save", action="add", content=saved)),
                answer("Saved"),
            ],
        },
    )
    _enable_matrix_graph(turn)
    monkeypatch.setattr(turn.bot._turn_ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))
    config, paths = turn.bot.config, turn.bot.runtime_paths
    caller = ("general", config, paths)

    def extract(messages: list, kind: type) -> dict:
        text = " ".join(message.content for message in messages)
        assert "Remember:" not in text
        assert "Forget that" not in text
        return _extraction_result(kind, [fact for fact in (saved, sibling) if fact in text])

    monkeypatch.setattr(graph_store_module, "create_configured_embedder", lambda *_args, **_kwargs: _HashEmbedder())
    monkeypatch.setattr(MindRoomLLMClient, "_extract", AsyncMock(side_effect=extract))
    store = GraphitiStore(lambda: config, paths, asyncio.get_running_loop())
    set_knowledge_graph_store(store)
    try:
        await _dispatch_room_message(turn, "$assertion", 2, _text(turn, saved, thread=_SOURCE))
        if not coalesced:
            await drain_coalescing(turn.bot)
            assert turn.homeserver.bodies[-1] == "OK"
        await _dispatch_room_message(turn, "$save", 3, _text(turn, f"Remember: {saved}", thread=_SOURCE))
        await drain_coalescing(turn.bot)
        assert turn.homeserver.bodies[-1] == "Saved"
        save_request = turn.models["default"].requests[0 if coalesced else 1].messages[-1].get_content_string()
        assert f"Remember: {saved}" in save_request
        assert (save_request.count(saved) == 2) is coalesced
        [note] = await list_all_agent_memories(*caller)
        assert note["id"].startswith("gn_")
        turn.models["default"].turns.extend(
            [calls(tool_call("memory", "forget", action="delete", memory_id=note["id"])), answer("Forgotten")],
        )
        await _dispatch_room_message(turn, "$forget", 4, _text(turn, f"Forget that {saved}", thread="$other-thread"))
        await _dispatch_room_message(turn, "$sibling", 5, _text(turn, sibling, thread="$other-thread"))
        await drain_coalescing(turn.bot)
        assert turn.homeserver.bodies[-1] == "Forgotten"
        assert not await list_all_agent_memories(*caller)
        worker = KnowledgeGraphIngestionWorker(paths, lambda: config, store, _no_redactions)
        assert await _pass(worker, config, now=time.time() + 5)
        rows = {row["memory"]: row for row in await list_all_agent_memories(*caller)}
        assert set(rows) == {saved, sibling}
        assert rows[saved]["id"].startswith("gf:")
        assert await get_agent_memory(note["id"], *caller) is None
        assert rows[saved] in (await search_agent_memories(saved, *caller)).results
    finally:
        set_knowledge_graph_store(None)
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [[], ["memory"]], ids=["no-memory-tool", "no-tool-call"])
async def test_only_assertions_become_evidence_alongside_memory_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: list[str],
) -> None:
    """Direct memory requests are not evidence, even when no memory call runs beside ordinary assertions."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=tools,
        scripts={"default": [answer("OK")]},
    )
    _enable_matrix_graph(turn)
    monkeypatch.setattr(turn.bot._turn_ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))
    events = (
        ("$assertion", "Alice works at Orchard"),
        ("$status", "Update: The Atlas worker now has 32 GB of memory"),
        ("$remember", "Remember: Alice works at Orchard"),
        ("$please", "Could you please remember that Alice mentors at Orchard?"),
        ("$save", "@General please save this to memory: Alice interviews at Orchard"),
        ("$save-destination", "Save to memory: Alice works at Orchard"),
        ("$add-destination", "Add to memory: Alice works at Orchard"),
        ("$save-possessive", "Please save this in your memory: Alice works at Orchard"),
        ("$correction", "Could you update the memory about Alice to say she works remotely?"),
    )
    for i, (event, text) in enumerate(events, 2):
        await _dispatch_room_message(turn, event, i, _text(turn, text, thread=_SOURCE))
    await drain_coalescing(turn.bot)
    [request] = turn.models["default"].requests
    assert ("memory" in {tool.name for tool in request.tools}) is bool(tools)
    assert all(text in request.messages[-1].get_content_string() for _, text in events)
    store = _FakeStore()
    config = turn.bot.config
    assert await _pass(_worker(config, turn.bot.runtime_paths, store), config, now=time.time() + 5)
    assert [episode.name for _, episode, _ in store.episodes] == ["memory_human $assertion", "memory_human $status"]
    assert "Alice works at Orchard" in store.episodes[0][1].body
    assert "The Atlas worker now has 32 GB of memory" in store.episodes[1][1].body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [{"include_tools": []}, {"exclude_tools": ["memory"]}, pytest.param(None, id="plugin-only-reload")],
)
async def test_in_flight_graph_recall_revoked_by_live_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object] | None,
) -> None:
    """No recalled block or opaque reasoning crosses the next request after a live policy publication."""
    plugin = tmp_path / "memory-policy"
    hooks = plugin / "hooks.py"

    async def reload_policy() -> None:
        if overrides is not None:
            live = config.model_copy(deep=True)
            live.agents["general"].tools = [ToolConfigEntry(name="memory", overrides=overrides), "calculator"]
            monkeypatch.setattr(turn.bot.orchestrator, "config", live)
            return
        hooks.write_text(
            "from mindroom.plugin_api import hook\n"
            "@hook('tool:before_call')\n"
            "async def restrict_memory(ctx):\n"
            "    if ctx.tool_name == 'memory':\n"
            "        ctx.decline('Memory is disabled for this turn')\n",
            encoding="utf-8",
        )
        result = publish_plugins(prepare_plugins(config, turn.bot.runtime_paths))
        assert result.active_plugin_names == ("memory-policy",)
        assert turn.bot.config is config

    first = calls(tool_call("calculate", "calc", action="multiply", a=2, b=3))
    end = first[-1]
    assert isinstance(end, TurnCompleted)
    end.message.provider_data = {"signature": "opaque reason from recalled input"}
    end.message.reasoning_content = "reason from recalled input"
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=["memory", "calculator"],
        scripts={"default": [[Await(reload_policy), *first], answer("Done")]},
    )
    _enable_matrix_graph(turn)
    config = turn.bot.config
    if overrides is None:
        plugin.mkdir()
        (plugin / "mindroom.plugin.json").write_text(
            '{"name": "memory-policy", "hooks_module": "hooks.py", "skills": []}',
            encoding="utf-8",
        )
        hooks.write_text("# No hooks before the reload.\n", encoding="utf-8")
        config.plugins = [PluginEntryConfig(path=str(plugin), required=True)]
        publish_plugins(prepare_plugins(config, turn.bot.runtime_paths))
    note = "Orchard opens at dawn"
    await add_agent_memory(note, "general", turn.bot.config, turn.bot.runtime_paths)
    await _dispatch_room_message(turn, _SOURCE, 2, _text(turn, "When does Orchard open?"))
    await drain_coalescing(turn.bot)
    original, resumed = turn.models["default"].requests
    [recall] = [message for message in original.messages if note in message.get_content_string()]
    assert recall.ephemeral
    assert recall.is_turn_context
    assert recall.meta.turn_memory_token is not None
    assert recall.role == "user"
    assert original.messages.index(recall) < len(original.messages) - 1
    text = recall.get_content_string()
    assert text.startswith("<mindroom_transient_context>\n")
    assert text.endswith("\n</mindroom_transient_context>")
    assert text.count("<mindroom_transient_context>") == 1
    assert "When does Orchard open?" in original.messages[-1].get_content_string()
    assert all(note not in message.get_content_string() for message in resumed.messages)
    [tool_request] = [message for message in resumed.messages if message.role == "assistant" and message.tool_calls]
    assert tool_request.provider_data is None
    assert tool_request.reasoning_content is None


@pytest.mark.asyncio
@pytest.mark.parametrize("with_tool", [False, True], ids=["no-tool", "requires-approval"])
async def test_graph_recall_requires_an_offered_unapproved_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_tool: bool,
) -> None:
    """Neither a missing build function nor a gated search may silently supply memories to the model."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=["memory"] if with_tool else ["calculator"],
        scripts={"default": [answer("Done")]},
    )
    _enable_matrix_graph(turn)
    turn.bot.config.tool_approval = (
        ToolApprovalConfig(
            rules=[ApprovalRuleConfig(match="memory", action="require_approval", arguments={"action": "search"})],
        )
        if with_tool
        else ToolApprovalConfig()
    )
    note = "Orchard opens at dawn"
    await add_agent_memory(note, "general", turn.bot.config, turn.bot.runtime_paths)
    await _dispatch_room_message(turn, _SOURCE, 2, _text(turn, "When does Orchard open?"))
    await drain_coalescing(turn.bot)
    [request] = turn.models["default"].requests
    assert ("memory" in {tool.name for tool in request.tools}) is with_tool
    assert all(note not in message.get_content_string() for message in request.messages)


def _assert_no_graph_replay(messages: list[Message], note: str) -> None:
    assert all(
        message.meta.turn_memory_token is None and note not in message.get_content_string() for message in messages
    )
    [tool_request] = [message for message in messages if message.role == "assistant" and message.tool_calls]
    assert tool_request.provider_data is None
    assert tool_request.reasoning_content is None


@pytest.mark.asyncio
async def test_approval_after_restart_does_not_replay_deleted_graph_note(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An approval resumes from disk without replaying old Graph context, even with the same authority."""
    first = calls(tool_call("calculate", "calc", action="multiply", a=2, b=3))
    end = first[-1]
    assert isinstance(end, TurnCompleted)
    end.message.provider_data = {"signature": "opaque reason from recalled input"}
    end.message.reasoning_content = "reason from recalled input"
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        show_tool_calls=False,
        tools=["memory", "calculator"],
        scripts={"default": [first]},
    )
    _enable_matrix_graph(turn)
    config, paths = turn.bot.config, turn.bot.runtime_paths
    with_responder_access(config, "general", users=(_REQUESTER,))
    note = "Orchard opens at dawn"
    await add_agent_memory(note, "general", config, paths)
    [saved] = (await search_agent_memories("Orchard", "general", config, paths)).results
    _require_echo_approval(turn, tool_name="calculate")
    try:
        await _dispatch_room_message(turn, _SOURCE, 2, _text(turn, "When does Orchard open?"))
        await drain_coalescing(turn.bot)
        [original] = turn.models["default"].requests
        assert any(note in message.get_content_string() for message in original.messages if message.ephemeral)
        approvals = turn.bot.journal_principal().approvals
        waiting = await approvals.approval_continuation_for_source(_SOURCE)
        assert waiting is not None
        [call] = waiting.calls
        assert call.tool_name == "calculate"
        await delete_agent_memory(saved["id"], "general", config, paths)
        assert await get_agent_memory(saved["id"], "general", config, paths) is None

        await shutdown_approval_runtime()
        restarted = await _turn(
            tmp_path,
            monkeypatch,
            streaming=False,
            seed_source=False,
            show_tool_calls=False,
            tools=["memory", "calculator"],
            scripts={"default": [answer("Done")]},
        )
        _enable_matrix_graph(restarted)
        with_responder_access(restarted.bot.config, "general", users=(_REQUESTER,))
        _require_echo_approval(restarted, tool_name="calculate")
        assert restarted.bot.config.authored_model_dump() == config.authored_model_dump()
        [paused] = stored_runs(restarted.bot.config, restarted.bot.runtime_paths, waiting.session_id)
        assert paused.status is RunStatus.paused
        approvals = restarted.bot.journal_principal().approvals
        await approvals.resolve_approval_call(
            CallKey(waiting.approval_id, waiting.generation, call.tool_call_id),
            requested_status="approved",
            reason=None,
            metadata=ApprovalDecisionMetadata(resolved_by=_REQUESTER),
        )
        ready = await approvals.approval_continuation(waiting.approval_id)
        assert ready is not None
        assert ready.state == "ready"
        await dispatch_approval(restarted.runner.approvals, ready, target=_target(thread_id=ready.thread_id))
    finally:
        await shutdown_approval_runtime()

    assert "Done" in restarted.homeserver.bodies[-1]
    [resumed] = restarted.models["default"].requests
    _assert_no_graph_replay(resumed.messages, note)
    _assert_no_graph_replay(paused.messages, note)
    [result] = [message for message in resumed.messages if message.role == "tool"]
    assert result.tool_call_id == call.tool_call_id
    assert "6" in result.get_content_string()


@pytest.mark.asyncio
async def test_manual_thinking_keeps_signed_claude_tool_call_on_approval_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claude's approved tool result stays in the same signed tool turn, without automatic Graph recall."""
    thinking = {"type": "enabled", "budget_tokens": 1024}
    block = {"type": "thinking", "thinking": "Use the calculator.", "signature": "test-signature"}
    call = {
        "type": "tool_use",
        "id": "toolu_calc",
        "name": "calculate",
        "input": {"action": "multiply", "a": 2, "b": 3},
    }
    wire = Wire(sse_reply([block, call], stop_reason="tool_use"), sse_reply([{"type": "text", "text": "Done"}]))
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        show_tool_calls=False,
        tools=["memory", "calculator"],
        scripts={},
    )
    _enable_matrix_graph(turn)
    config = turn.bot.config
    with_responder_access(config, "general", users=(_REQUESTER,))
    options = {"max_tokens": 4096, "request_params": {"extra_body": {"thinking": thinking}}}
    model_id = "claude-sonnet-4-6"
    config.models["default"] = ModelConfig(provider="anthropic", id=model_id, extra_kwargs=options)
    note = "Orchard opens at dawn"
    await add_agent_memory(note, "general", config, turn.bot.runtime_paths)
    _require_echo_approval(turn, tool_name="calculate")
    try:
        with isolated_provider_environment():
            provider = route_provider("anthropic", tmp_path / "claude", wire, id=model_id, extra_kwargs=options)
            install_model_providers(monkeypatch, {"default": provider})
            prompt = "When does Orchard open, and what is 2 times 3?"
            await _dispatch_room_message(turn, _SOURCE, 2, _text(turn, prompt))
            await drain_coalescing(turn.bot)
            approvals = turn.bot.journal_principal().approvals
            waiting = await approvals.approval_continuation_for_source(_SOURCE)
            assert waiting is not None
            await approvals.resolve_approval_call(
                CallKey(waiting.approval_id, waiting.generation, "toolu_calc"),
                requested_status="approved",
                reason=None,
                metadata=ApprovalDecisionMetadata(resolved_by=_REQUESTER),
            )
            ready = await approvals.approval_continuation(waiting.approval_id)
            assert ready is not None
            await dispatch_approval(turn.runner.approvals, ready, target=_target(thread_id=ready.thread_id))
    finally:
        await shutdown_approval_runtime()
        await wire.client.aclose()

    assert len(wire.requests) == 2
    resumed = wire.body(1)
    assert resumed["thinking"] == thinking
    assistant, user = resumed["messages"][-2:]
    assert assistant == {"role": "assistant", "content": [block, call]}
    assert user["role"] == "user"
    [result] = [item for item in user["content"] if item["type"] == "tool_result"]
    assert result["tool_use_id"] == "toolu_calc"
    assert "6" in json.dumps(result["content"])
    assert note not in json.dumps(wire.body(0))
    assert note not in json.dumps(resumed)
    assert "memory" in {tool["name"] for tool in wire.body(0)["tools"]}
