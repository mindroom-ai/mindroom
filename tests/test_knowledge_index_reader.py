"""The published index reader: in-process search with its own threads and a deadline."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

import mindroom.knowledge.index_reader as index_reader_module
from mindroom.ai_policy import AIPolicyError, agent_ai_policy_scope
from mindroom.config.main import Config
from mindroom.config.memory import MemoryConfig
from mindroom.knowledge.index_metadata import new_publication, save_publication
from mindroom.knowledge.index_reader import PublishedIndexReader
from mindroom.knowledge.indexing_config import IndexingSettings
from mindroom.knowledge.vector_store import KnowledgeCollection, StoredRow
from mindroom.message_target import MessageTarget
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.knowledge_test_support import collection_meta
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


class _Embedder:
    def __init__(self, *, stall: bool = False) -> None:
        self.stall = stall
        self.texts: list[str] = []

    async def aembed(self, texts: Sequence[str], *, purpose: str) -> list[list[float]]:
        del purpose
        self.texts.extend(texts)
        if self.stall:
            await asyncio.Event().wait()
        return [[1.0, 0.0] for _text in texts]


def _reader(tmp_path: Path, embedder: _Embedder) -> PublishedIndexReader:
    # Parsed from stored metadata, as the publication's own settings are, so the two compare equal.
    settings = IndexingSettings.from_metadata(
        {
            "base_id": "docs",
            "storage_root": str(tmp_path),
            "knowledge_path": str(tmp_path / "docs"),
            "mode": "semantic",
            "embedder_provider": "openai",
            "embedder_model": "text-embedding-3-small",
            "embedder_host": "",
            "embedder_dimensions": "2",
            "chunk_size": "1000",
            "chunk_overlap": "100",
            "repo_identity": "",
            "git_branch": "",
            "git_lfs": "",
            "git_skip_hidden": "",
            "git_include_patterns": "",
            "git_exclude_patterns": "",
            "include_extensions": ".md",
            "exclude_extensions": "",
            "vector_store": "sqlite-1",
        },
    )
    assert settings is not None
    collection = KnowledgeCollection(path=tmp_path, name="docs")
    collection.create(collection_meta(settings.to_metadata()))
    collection.write_file(
        "a.md",
        (1, 5, "digest"),
        [StoredRow(id="a1", document="alpha", metadata={"source_path": "a.md"}, embedding=[1.0, 0.0])],
    )
    save_publication(
        tmp_path,
        new_publication(
            settings=settings,
            collection=collection.name,
            indexed_count=1,
            source_signature="signature",
            published_revision=None,
        ),
    )
    return PublishedIndexReader(tmp_path, embedder, settings, memory_config=MemoryConfig())


@pytest.mark.asyncio
async def test_search_does_not_need_the_shared_default_executor(tmp_path: Path) -> None:
    """A search still answers while every thread of the event loop's default executor is busy."""
    reader = _reader(tmp_path, _Embedder())
    release = threading.Event()
    loop = asyncio.get_running_loop()
    busy_executor = ThreadPoolExecutor(1)
    loop.set_default_executor(busy_executor)
    blocked = loop.run_in_executor(None, release.wait)
    try:
        hits = await asyncio.wait_for(reader.asearch("alpha", limit=1), timeout=5)
    finally:
        release.set()
        await blocked
        busy_executor.shutdown()

    assert [hit.content for hit in hits] == ["alpha"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["snapshot", "live-principal"])
async def test_search_checks_runtime_policy_before_embedding(tmp_path: Path, mode: str) -> None:
    """A detached policy or a newly tightened live principal cap blocks the retained embedder."""
    config = Config.model_validate({"agents": {"agent": {"display_name": "Agent"}}})
    live = config.model_copy(deep=True)
    live.agents["agent"].allow_ai_tags = ["local"]
    snapshot = config if mode == "live-principal" else Config.model_validate({"ai_policy": {"default": ["local"]}})
    context = make_test_tool_runtime_context(
        agent_name="agent",
        target=MessageTarget.resolve("!room:localhost", None, "$event"),
        requester_id="@user:localhost",
        client=Mock(),
        config=snapshot,
        config_provider=(lambda: live) if mode == "live-principal" else None,
        runtime_paths=test_runtime_paths(tmp_path),
        conversation_reader=Mock(),
        relations=Mock(),
    )
    embedder = _Embedder()
    reader = _reader(tmp_path, embedder)
    with (
        tool_runtime_context(context),
        agent_ai_policy_scope(config, "agent"),
        pytest.raises(AIPolicyError, match=r"memory\.embedder"),
    ):
        await reader.asearch("alpha", limit=1)
    assert embedder.texts == []


@pytest.mark.asyncio
async def test_a_stalled_embedder_times_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An embedder that never answers ends the search at the deadline instead of hanging prompt assembly."""
    monkeypatch.setattr(index_reader_module, "_SEARCH_TIMEOUT_SECONDS", 0.05)
    reader = _reader(tmp_path, _Embedder(stall=True))

    with pytest.raises(TimeoutError):
        await reader.asearch("alpha", limit=1)


@pytest.mark.asyncio
async def test_a_long_query_is_embedded_truncated_but_searched_in_full(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prompt longer than a chunk embeds only its first chunk-size characters; the hybrid search gets all of it."""
    embedder = _Embedder()
    reader = _reader(tmp_path, embedder)
    chunk_size = int(reader.settings.chunk_size)
    query = "x" * (chunk_size * 2) + " alpha"
    searched: list[str] = []
    search = KnowledgeCollection.search

    def recording_search(self: KnowledgeCollection, *args: object, **kwargs: object) -> object:
        searched.append(str(kwargs["query"]))
        return search(self, *args, **kwargs)

    monkeypatch.setattr(KnowledgeCollection, "search", recording_search)

    hits = await reader.asearch(query, limit=1)

    assert embedder.texts == [query[:chunk_size]]
    assert searched == [query]
    assert [hit.content for hit in hits] == ["alpha"]
