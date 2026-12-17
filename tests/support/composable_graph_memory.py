"""Fixtures shared by graph-memory composition tests."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom.config.main import Config
from mindroom.knowledge_graph.episodes import render_episodes
from mindroom.knowledge_graph.names import entity_names
from mindroom.knowledge_graph.store import bind_knowledge_graph_store
from mindroom.session_ids import create_session_id
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.test_knowledge_graph_tool import FACT, _Store

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.knowledge_graph.store import EpisodeKind
    from mindroom.session_storage.store import LoggedRun

GRAPH_TEXT = "The Atlas observatory is operational."
COMPOSED_TEST_MODELS = {"default": {"provider": "openai", "id": "test-model"}}


def composed_graph_config(selector: object, *, private: bool = False, **extra: object) -> Config:
    """Give an agent a graph and select its memory backend."""
    agent = {"display_name": "Mind", "knowledge_graph": True, "tools": ["memory"]}
    if private:
        agent["private"] = {"per": "user"}
    return Config.model_validate(
        {
            "models": COMPOSED_TEST_MODELS,
            "defaults": {"tools": []},
            "agents": {"mind": agent},
            "knowledge_graph": {"model": "default"},
            "memory": {"backend": selector},
            **extra,
        },
    )


@pytest.fixture
def graph_search(monkeypatch: pytest.MonkeyPatch) -> Iterator[AsyncMock]:
    """Return a current fact from the graph service boundary."""
    search = AsyncMock(return_value=[replace(FACT, fact=GRAPH_TEXT, invalid_at=None)])
    monkeypatch.setattr(_Store, "search_facts", search)
    store = _Store()
    bind_knowledge_graph_store(lambda: store)
    yield search
    bind_knowledge_graph_store(None)


def matrix_identity() -> ToolExecutionIdentity:
    """Use one real Matrix-shaped thread identity across requests and approval."""
    room_id, thread_id = "!room:example.test", "$root"
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name="mind",
        requester_id="@alice:example.test",
        room_id=room_id,
        thread_id=thread_id,
        resolved_thread_id=thread_id,
        session_id=create_session_id(room_id, thread_id),
    )


def episode_text(config: Config, turns: list[LoggedRun], kind: EpisodeKind, *, agent_name: str = "mind") -> str:
    """Render the graph evidence from actual saved runs."""
    return "\n".join(
        item.episode.body
        for item in render_episodes(
            turns,
            thread_kind="conversation",
            episode_kind=kind,
            agent_name=agent_name,
            settings=config.knowledge_graph.ingest,
            names=entity_names(config, {}),
            display_names={},
        )
    )
