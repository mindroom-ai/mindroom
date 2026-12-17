"""Graph recall keeps its ingestion and outbound-reranking boundaries in live turn flows."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.ai import ai_response
from mindroom.ai_policy_audit import audit_ai_policy
from mindroom.config.main import Config
from mindroom.history.run_checkpoint import link_response_event
from mindroom.knowledge_graph.store import bind_knowledge_graph_store
from mindroom.memory.functions import add_agent_memory, build_memory_prompt_parts
from mindroom.session_ids import create_session_id
from mindroom.session_storage.agent_storage import create_session_storage
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fixture_helpers import test_runtime_paths as make_runtime_paths
from tests.support.turn_mocks import install_model_providers, make_turn_context, make_visible_message
from tests.test_knowledge_graph_ingestion import _FakeStore, _pass, _worker
from tests.test_knowledge_graph_tool import FACT, _Store
from tests.test_memory_file_backend import _semantic_index

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_FACT = "The Atlas observatory is operational."
_WRITER = "The Atlas observatory needs a checklist."
_PROMPT = "What happened at the Atlas observatory?"


@pytest.fixture
def graph_search(monkeypatch: pytest.MonkeyPatch) -> Iterator[AsyncMock]:
    """Return one current fact at the graph read boundary."""
    search = AsyncMock(return_value=[replace(FACT, fact=_FACT, invalid_at=None)])
    monkeypatch.setattr(_Store, "search_facts", search)
    store = _Store()
    bind_knowledge_graph_store(lambda: store)
    yield search
    bind_knowledge_graph_store(None)


@pytest.mark.asyncio
async def test_thread_fallback_cannot_reingest_a_graph_informed_reply_behind_the_cursor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
) -> None:
    """Both events of a split reply remain context even after the agent opts out of automatic recall."""
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {"mind": {"display_name": "Mind", "knowledge_graph": True, "tools": ["calculator"]}},
            "defaults": {"tools": [], "num_history_runs": 1, "compaction": {"enabled": False}},
            "memory": {"backend": "knowledge_graph"},
            "knowledge_graph": {"model": "default", "ingest": {"idle_seconds": 1}},
        },
    )
    paths = make_runtime_paths(tmp_path)
    persist_entity_accounts(config, paths, usernames={"mind": "bot"})
    now = int(time.time())
    monkeypatch.setattr("mindroom.session_storage.store.time", lambda: now)
    room, requester = "!room:localhost", "@alice:localhost"
    session_id = create_session_id(room, "$root")
    ctx = make_turn_context(
        "mind",
        session_id=session_id,
        requester_id=requester,
        room_id=room,
        thread_id="$root",
        reply_to_event_id="$root",
    )
    calculation = calls(tool_call("calculate", "sum", action="add", a=2, b=3))
    continuation = "The crew is already taking measurements."
    model = ScriptedModel([answer(f"{_FACT}\n\n{continuation}"), calculation, answer("Five.")])
    install_model_providers(monkeypatch, {"default": model})
    first = await ai_response(replace(ctx, prompt=_PROMPT + " notes" * 10_000), paths, config)
    assert first.completed is not None, first.text
    assert first.completed.run_id is not None
    storage = create_session_storage("mind", config, paths, None)
    # Delivery links only the first Matrix event for a split reply.
    link_response_event(storage, session_id, first.completed.run_id, "$reply")
    graph = _FakeStore()
    worker = _worker(config, paths, graph)
    assert await _pass(worker, config, now=now + 5)
    first_episodes = len(graph.episodes)
    assert all(_FACT not in episode.body and continuation not in episode.body for _, episode, _ in graph.episodes)

    # The second turn uses Matrix fallback (not the stored run) and doesn't recall the graph itself.
    now += 10
    prompt = "A new dome arrived today. What is 2 plus 3?"
    seen = [
        make_visible_message(sender="@bot:localhost", body=_FACT, event_id="$reply"),
        make_visible_message(sender="@bot:localhost", body=continuation, event_id="$continuation"),
    ]
    later = replace(ctx, prompt=prompt, reply_to_event_id="$next", thread_history=seen)
    updated = config.authored_model_dump()
    updated["models"]["default"]["context_window"] = 8_000
    updated["memory"]["backend"] = "none"  # Keep the legacy graph tools and ingestion, not automatic recall.
    legacy = Config.model_validate(updated)
    second = await ai_response(later, paths, legacy)
    assert second.completed is not None, second.text
    graph_search.assert_awaited_once()
    fallback = "\n".join(m.get_content_string() for m in model.requests[1].messages if m.meta.own_thread_message)
    assert _FACT in fallback
    assert continuation in fallback
    assert await _pass(_worker(legacy, paths, graph), legacy, now=now + 5)
    later_bodies = "\n".join(episode.body for _, episode, _ in graph.episodes[first_episodes:])
    assert _FACT not in later_bodies
    assert continuation not in later_bodies
    assert "A new dome arrived today" in later_bodies
    assert '"result": 5.0' in later_bodies
    assert "Mind: Five." in later_bodies


@pytest.mark.parametrize(
    ("backend", "mode", "provider", "global_rerank", "agent_rerank", "active"),
    [
        ("file+knowledge_graph", "keyword", "typesafe", None, None, False),
        ("file+knowledge_graph", "semantic", "cohere", None, None, False),
        ("file+knowledge_graph", "semantic", "typesafe", None, None, True),
        ("file+knowledge_graph", "semantic", "cohere", False, True, True),
        ("file+knowledge_graph", "semantic", "cohere", True, False, False),
        ("knowledge_graph", "keyword", "cohere", None, None, False),
    ],
)
@pytest.mark.asyncio
async def test_pooled_reranker_and_audit_respect_the_effective_search_opt_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    backend: str,
    mode: str,
    provider: str,
    global_rerank: bool | None,
    agent_rerank: bool | None,
    active: bool,
) -> None:
    """A configured reranker alone doesn't authorize sending private memory and graph evidence to it."""
    reranker = {"provider": provider} | ({"model": "test-rerank"} if provider == "cohere" else {})
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "mind": {
                    "display_name": "Mind",
                    "knowledge_graph": True,
                    "memory_search": {"rerank": agent_rerank},
                    "allow_ai_tags": ["approved"],
                },
            },
            "memory": {"backend": backend, "search": {"mode": mode, "rerank": global_rerank}},
            "knowledge_graph": {"model": "default"},
            "reranker": reranker | {"tags": ["approved"]},
        },
    )
    paths = make_runtime_paths(tmp_path)
    if backend.startswith("file"):
        await add_agent_memory(_WRITER, "mind", config, paths)
        _semantic_index(monkeypatch, [(_WRITER, 0.9)])
    judge = Mock(ascore=AsyncMock(return_value=[0.9, 0.9]))
    monkeypatch.setattr("mindroom.knowledge.utils.build_reranker", AsyncMock(return_value=judge))

    parts = await build_memory_prompt_parts("Atlas observatory", "mind", config, paths, recall_graph=True)

    graph_search.assert_awaited_once()
    assert _FACT in parts.ephemeral_recall
    if backend.startswith("file"):
        assert _WRITER in parts.ephemeral_recall
    assert judge.ascore.await_count == int(active)
    if active:
        _, candidates = judge.ascore.await_args.args
        assert len(candidates) == 2
    sites = {row["site"] for row in audit_ai_policy(config)["entries"] if row["purpose"] == "rerank"}
    assert sites == ({"reranker", "agents.mind.reranker"} if active else set())
