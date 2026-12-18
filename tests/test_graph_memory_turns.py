"""Graph memory evidence admission through real Matrix turns."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom.coalescing.batch import requester_coalescing_key
from mindroom.config.agent import AgentPrivateConfig
from mindroom.config.knowledge_graph import KnowledgeGraphConfig
from mindroom.knowledge_graph import store as graph_store_module
from mindroom.knowledge_graph.clients import MindRoomLLMClient
from mindroom.knowledge_graph.ingestion import KnowledgeGraphIngestionWorker
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.knowledge_graph.store import GraphitiStore, set_knowledge_graph_store
from mindroom.matrix.thread_history_result import ThreadHistoryResult
from mindroom.memory.functions import (
    get_agent_memory,
    list_all_agent_memories,
    search_agent_memories,
)
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from tests.fakes.scripted_model import answer, calls, tool_call
from tests.response_runner_helpers import _target
from tests.support.turn_inputs import drain_coalescing
from tests.test_graph_memory_provider import _extraction_result
from tests.test_knowledge_graph_ingestion import _FakeStore, _no_redactions, _pass, _worker
from tests.test_knowledge_graph_store import _HashEmbedder
from tests.test_reply_endings_characterization import (
    _REQUESTER,
    _ROOM,
    _SOURCE,
    _dispatch_room_message,
    _turn,
)
from tests.test_response_payload_preparation import _held, _preparation, _request

if TYPE_CHECKING:
    from pathlib import Path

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
    originals = [m.get_content_string() for m in request.messages if m.role == "user" and not m.is_turn_context]
    assert all(any(text in message for message in originals) for _, text in events)
    store = _FakeStore()
    config = turn.bot.config
    assert await _pass(_worker(config, turn.bot.runtime_paths, store), config, now=time.time() + 5)
    assert [episode.name for _, episode, _ in store.episodes] == ["memory_human $assertion", "memory_human $status"]
    assert "Alice works at Orchard" in store.episodes[0][1].body
    assert "The Atlas worker now has 32 GB of memory" in store.episodes[1][1].body
