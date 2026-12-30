"""Tests for the file-backed memory implementation and file-specific facade paths."""
# ruff: noqa: D103, ANN201

from __future__ import annotations

import asyncio
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal
from unittest.mock import patch

import pytest
from pydantic import TypeAdapter

import mindroom.knowledge.rerank as rerank_module
import mindroom.memory._semantic_file_search as semantic_file_search
import mindroom.memory.file_backend as file_backend_module
import mindroom.memory.functions as memory_functions
from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.knowledge import KnowledgeBaseConfig, KnowledgeRerankerConfig, RerankerConfig
from mindroom.config.main import Config
from mindroom.config.memory import AgentMemorySearchConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools.memory import MemoryTools
from mindroom.knowledge.availability import KnowledgeAvailability
from mindroom.knowledge.file_memory_knowledge import resolve_file_memory_knowledge
from mindroom.knowledge.read_protocol import DISTANCE_KEY, SearchHit
from mindroom.knowledge.utils import KnowledgeBaseAccessResolution
from mindroom.knowledge.vector_store import KnowledgeCollection, StoredRow
from mindroom.memory.entrypoint_snapshots import ConversationRef
from mindroom.memory.file_backend import FileMemoryBackend
from mindroom.memory.functions import MemoryPromptParts
from mindroom.memory.functions import add_agent_memory as public_add_agent_memory
from mindroom.memory.functions import build_memory_prompt_parts as public_build_memory_prompt_parts
from mindroom.memory.functions import delete_agent_memory as public_delete_agent_memory
from mindroom.memory.functions import get_agent_memory as public_get_agent_memory
from mindroom.memory.functions import list_all_agent_memories as public_list_all_agent_memories
from mindroom.memory.functions import search_agent_memories as public_search_agent_memories
from mindroom.memory.functions import store_conversation_memory as public_store_conversation_memory
from mindroom.memory.functions import update_agent_memory as public_update_agent_memory
from mindroom.memory.shared import FILE_MEMORY_ENTRY_PATTERN, MemoryNotFoundError
from mindroom.prompt_rendering.templates import render_prompt_template
from mindroom.prompts import PROMPT_DEFAULTS
from mindroom.timing import timing_scope
from mindroom.token_counting.families import load_o200k
from mindroom.tool_system.runtime_context import current_execution_identity, detached_tool_scope
from mindroom.tool_system.worker_routing import (
    ToolExecutionIdentity,
    agent_scope_root_path,
    agent_workspace_root_path,
    private_instance_scope_root_path,
    resolve_worker_key,
)
from tests.fakes.knowledge import install_recording_refresh_scheduler
from tests.knowledge_test_support import collection_meta
from tests.memory_test_support import MockTeamConfig, memory_context
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from tests.fakes.knowledge import RecordingRefreshScheduler


async def add_agent_memory(
    content: str,
    agent_name: str,
    config: Config,
) -> None:
    await public_add_agent_memory(
        content,
        agent_name,
        config,
        runtime_paths_for(config),
        execution_identity=current_execution_identity(),
    )


def append_agent_daily_memory(
    content: str,
    agent_name: str,
    config: Config,
):
    return memory_functions.append_agent_daily_memory(
        content,
        agent_name,
        config,
        runtime_paths_for(config),
        current_execution_identity(),
    )


async def search_agent_memories(
    query: str,
    agent_name: str,
    config: Config,
    limit: int = 3,
):
    outcome = await public_search_agent_memories(
        query,
        agent_name,
        config,
        runtime_paths_for(config),
        limit,
        current_execution_identity(),
    )
    assert outcome.degraded_reason is None
    return outcome.results


async def list_all_agent_memories(
    agent_name: str,
    config: Config,
    limit: int = 100,
):
    return await public_list_all_agent_memories(
        agent_name,
        config,
        runtime_paths_for(config),
        limit,
        current_execution_identity(),
    )


async def get_agent_memory(
    memory_id: str,
    agent_name: str,
    config: Config,
):
    return await public_get_agent_memory(
        memory_id,
        agent_name,
        config,
        runtime_paths_for(config),
        current_execution_identity(),
    )


async def update_agent_memory(
    memory_id: str,
    content: str,
    agent_name: str,
    config: Config,
) -> None:
    await public_update_agent_memory(
        memory_id,
        content,
        agent_name,
        config,
        runtime_paths_for(config),
        current_execution_identity(),
    )


async def delete_agent_memory(
    memory_id: str,
    agent_name: str,
    config: Config,
) -> None:
    await public_delete_agent_memory(
        memory_id,
        agent_name,
        config,
        runtime_paths_for(config),
        current_execution_identity(),
    )


async def build_memory_prompt_parts(
    prompt: str,
    agent_name: str,
    config: Config,
) -> MemoryPromptParts:
    return await public_build_memory_prompt_parts(
        prompt,
        agent_name,
        config,
        runtime_paths_for(config),
        current_execution_identity(),
    )


async def store_conversation_memory(
    prompt: str,
    agent_name: str | list[str],
    session_id: str,
    config: Config,
) -> None:
    await public_store_conversation_memory(
        prompt,
        agent_name,
        session_id,
        config,
        runtime_paths_for(config),
        execution_identity=current_execution_identity(),
    )


def _team_memory_file(storage_path: Path, team_scope_id: str) -> Path:
    return storage_path / "team_memory" / team_scope_id / "MEMORY.md"


def _identity(name: str, agent_name: str = "general") -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name=agent_name,
        requester_id=f"@{name}:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=f"session-{name}",
    )


@pytest.fixture(autouse=True)
def refresh_scheduler(monkeypatch: pytest.MonkeyPatch) -> RecordingRefreshScheduler:
    """Record semantic refreshes instead of starting real refresh children that outlive the test.

    A child still starting when the test's event loop closes hangs the loop's teardown.
    """
    return install_recording_refresh_scheduler(monkeypatch)


@pytest.fixture
def storage_path(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def config(storage_path: Path) -> Config:
    runtime_paths = resolve_runtime_paths(
        config_path=storage_path / "config.yaml",
        storage_path=storage_path,
        process_env={
            "MATRIX_HOMESERVER": "http://localhost:8008",
            "MINDROOM_NAMESPACE": "",
        },
    )
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General"),
                "calculator": AgentConfig(display_name="Calculator"),
                "a_b": AgentConfig(display_name="A B"),
                "c": AgentConfig(display_name="C"),
                "a": AgentConfig(display_name="A"),
                "b_c": AgentConfig(display_name="B C"),
            },
        ),
        runtime_paths,
    )
    config.memory.backend = "file"
    return config


def test_semantic_memory_index_is_a_runtime_config_overlay(storage_path: Path, config: Config) -> None:
    """Synthetic file-memory indexes must not leak into authored config serialization."""
    root = storage_path / "workspace"

    resolution = resolve_file_memory_knowledge(
        scope_user_id="agent_general",
        root=root,
        config=config,
        search_config=config.memory.search,
    )
    knowledge_config = resolution.config
    base_id = resolution.base_id

    assert knowledge_config.knowledge_bases[base_id].path == str(root.resolve())
    assert knowledge_config.runtime_knowledge_base_overlay(base_id) is knowledge_config.knowledge_bases[base_id]
    assert base_id not in knowledge_config.authored_model_dump().get("knowledge_bases", {})
    assert base_id not in config.knowledge_bases
    assert config.runtime_knowledge_base_overlay(base_id) is None
    assert knowledge_config.memory is config.memory


@pytest.mark.parametrize(
    "base_id",
    ["", " ", ".", "..", "group/research", "group\\research", "foo\nbar", "foo\rbar", "__agent_private__:mind"],
)
def test_runtime_knowledge_base_overlay_rejects_unsafe_ids(
    storage_path: Path,
    config: Config,
    base_id: str,
) -> None:
    """Runtime overlays must enforce the same ID constraints as authored bases."""
    runtime_base = KnowledgeBaseConfig(path=str(storage_path / "workspace"))

    with pytest.raises(ValueError, match="knowledge_bases keys"):
        config.with_runtime_knowledge_base_overlay(base_id, runtime_base)


@pytest.mark.asyncio
async def test_semantic_memory_search_uses_ready_published_index_without_refresh(
    storage_path: Path,
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    refresh_scheduler: RecordingRefreshScheduler,
) -> None:
    root = storage_path / "memory-root"
    memory_file = root / "memory" / "2026-06-02.md"
    memory_file.parent.mkdir(parents=True)
    memory_file.write_text("Published semantic memory.\n", encoding="utf-8")
    runtime_paths = runtime_paths_for(config)

    class FakeKnowledge:
        async def asearch(self, query: str, limit: int) -> list[SearchHit]:
            assert query == "semantic memory"
            assert limit == 5
            return [
                SearchHit(
                    content="Published semantic memory.",
                    meta_data={"source_path": "memory/2026-06-02.md", DISTANCE_KEY: 0.2},
                ),
            ]

    access_base_ids: list[str] = []

    async def resolve_access(
        base_id: str,
        access_config: Config,
        access_runtime_paths: object,
        *,
        execution_identity: object = None,
    ) -> object:
        del execution_identity
        access_base_ids.append(base_id)
        assert access_runtime_paths == runtime_paths
        base_config = access_config.knowledge_bases[base_id]
        assert base_config.path == str(root.resolve())
        assert base_config.include_patterns == ["memory/**/*.md"]
        assert base_config.include_extensions == [".md"]
        return SimpleNamespace(knowledge=FakeKnowledge(), availability=KnowledgeAvailability.READY)

    def list_files(*_args: object, **_kwargs: object) -> list[Path]:
        return [memory_file.resolve()]

    monkeypatch.setattr(semantic_file_search, "list_knowledge_files", list_files)
    monkeypatch.setattr(semantic_file_search, "resolve_knowledge_base_access_async", resolve_access)

    results = await semantic_file_search.search_semantic_file_memories(
        "semantic memory",
        scope_user_id="agent_general",
        root=root,
        config=config,
        runtime_paths=runtime_paths,
        search_config=config.memory.search,
        limit=5,
    )

    assert results[0]["memory"] == "Published semantic memory."
    assert access_base_ids
    assert refresh_scheduler.scheduled == []


@pytest.mark.asyncio
async def test_semantic_memory_scores_each_hit_by_its_similarity(
    storage_path: Path,
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A semantic hit scores its similarity, one minus its cosine distance."""
    root = storage_path / "memory-root"
    memory_file = root / "memory" / "notes.md"
    memory_file.parent.mkdir(parents=True)
    memory_file.write_text("Close note.\nFar note.\n", encoding="utf-8")

    class FakeKnowledge:
        async def asearch(self, _query: str, _limit: int) -> list[SearchHit]:
            return [
                SearchHit(content="Close note.", meta_data={"source_path": "memory/notes.md", DISTANCE_KEY: 0.25}),
                SearchHit(content="Far note.", meta_data={"source_path": "memory/notes.md", DISTANCE_KEY: 0.75}),
            ]

    async def resolve_access(*_args: object, **_kwargs: object) -> object:
        return SimpleNamespace(knowledge=FakeKnowledge(), availability=KnowledgeAvailability.READY)

    monkeypatch.setattr(semantic_file_search, "list_knowledge_files", lambda *_args: [memory_file.resolve()])
    monkeypatch.setattr(semantic_file_search, "resolve_knowledge_base_access_async", resolve_access)

    results = await semantic_file_search.search_semantic_file_memories(
        "note",
        scope_user_id="agent_general",
        root=root,
        config=config,
        runtime_paths=runtime_paths_for(config),
        search_config=config.memory.search,
        limit=5,
    )

    assert [(result["memory"], result["score"]) for result in results] == [("Close note.", 0.75), ("Far note.", 0.25)]


@pytest.mark.asyncio
async def test_semantic_memory_scores_the_hits_the_owned_store_returns(
    storage_path: Path,
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hits from a real collection search score as one minus their cosine distance, nearest first."""
    root = storage_path / "memory-root"
    memory_file = root / "memory" / "notes.md"
    memory_file.parent.mkdir(parents=True)
    memory_file.write_text("Close note.\nFar note.\n", encoding="utf-8")
    collection = KnowledgeCollection(path=storage_path, name="mindroom_knowledge_memory_hits")
    collection.create(collection_meta())
    collection.write_file(
        "memory/notes.md",
        (1, 1, "notes"),
        [
            StoredRow(
                id=row_id,
                document=document,
                metadata={"source_path": "memory/notes.md", "name": "notes"},
                embedding=embedding,
            )
            for row_id, document, embedding in (("far", "Far note.", [0.0, 1.0]), ("close", "Close note.", [1.0, 0.0]))
        ],
    )
    hits = collection.search([1.0, 0.0], limit=2)

    class RealHitsKnowledge:
        async def asearch(self, _query: str, _limit: int) -> list[SearchHit]:
            return hits

    async def resolve_access(*_args: object, **_kwargs: object) -> object:
        return SimpleNamespace(knowledge=RealHitsKnowledge(), availability=KnowledgeAvailability.READY)

    monkeypatch.setattr(semantic_file_search, "list_knowledge_files", lambda *_args: [memory_file.resolve()])
    monkeypatch.setattr(semantic_file_search, "resolve_knowledge_base_access_async", resolve_access)

    results = await semantic_file_search.search_semantic_file_memories(
        "note",
        scope_user_id="agent_general",
        root=root,
        config=config,
        runtime_paths=runtime_paths_for(config),
        search_config=config.memory.search,
        limit=5,
    )

    assert [result["memory"] for result in results] == ["Close note.", "Far note."]
    assert [result["score"] for result in results] == [pytest.approx(1.0, abs=1e-6), pytest.approx(0.0, abs=1e-6)]


class _FakeSemanticTimingKnowledge:
    async def asearch(self, query: str, limit: int) -> list[SearchHit]:
        assert query == "semantic memory"
        assert limit == 5
        return [
            SearchHit(
                content="Published semantic memory.",
                meta_data={"source_path": "memory/2026-06-02.md", DISTANCE_KEY: 0.2},
            ),
        ]


@pytest.mark.asyncio
async def test_semantic_memory_search_emits_nested_query_timings(
    storage_path: Path,
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = storage_path / "memory-root"
    memory_file = root / "memory" / "2026-06-02.md"
    memory_file.parent.mkdir(parents=True)
    memory_file.write_text("Published semantic memory.\n", encoding="utf-8")
    runtime_paths = runtime_paths_for(config)
    fake_knowledge = _FakeSemanticTimingKnowledge()

    async def resolve_access(*_args: object, **_kwargs: object) -> object:
        return SimpleNamespace(knowledge=fake_knowledge, availability=KnowledgeAvailability.READY)

    emitted: list[tuple[str, str | None]] = []

    def emit_timing(label: str, _start: float, **_event_data: object) -> None:
        emitted.append((label, timing_scope.get()))

    monkeypatch.setattr(semantic_file_search, "list_knowledge_files", lambda *_args, **_kwargs: [memory_file.resolve()])
    monkeypatch.setattr(semantic_file_search, "resolve_knowledge_base_access_async", resolve_access)
    monkeypatch.setattr(semantic_file_search, "emit_elapsed_timing", emit_timing)

    token = timing_scope.set("scope-123")
    try:
        results = await semantic_file_search.search_semantic_file_memories(
            "semantic memory",
            scope_user_id="agent_general",
            root=root,
            config=config,
            runtime_paths=runtime_paths,
            search_config=config.memory.search,
            limit=5,
        )
    finally:
        timing_scope.reset(token)

    assert [result["memory"] for result in results] == ["Published semantic memory."]
    assert ("system_prompt_assembly.memory_search.semantic.published_index.resolve", "scope-123") in emitted
    assert ("system_prompt_assembly.memory_search.semantic.published_index.schedule_refresh", "scope-123") in emitted
    assert ("system_prompt_assembly.memory_search.semantic.knowledge_search", "scope-123") in emitted
    assert ("system_prompt_assembly.memory_search.semantic.vector_query", "scope-123") in emitted
    assert ("system_prompt_assembly.memory_search.semantic.result_conversion", "scope-123") in emitted


@pytest.mark.asyncio
async def test_semantic_memory_missing_knowledge_index_schedules_refresh_and_raises_fallback(
    storage_path: Path,
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    refresh_scheduler: RecordingRefreshScheduler,
) -> None:
    root = storage_path / "memory-root"
    memory_file = root / "memory" / "2026-06-02.md"
    memory_file.parent.mkdir(parents=True)
    memory_file.write_text("Serialized semantic memory.\n", encoding="utf-8")

    def list_files(*_args: object, **_kwargs: object) -> list[Path]:
        return [memory_file.resolve()]

    async def resolve_access(*_args: object, **_kwargs: object) -> KnowledgeBaseAccessResolution:
        return KnowledgeBaseAccessResolution(knowledge=None, availability=KnowledgeAvailability.INITIALIZING)

    monkeypatch.setattr(semantic_file_search, "list_knowledge_files", list_files)
    monkeypatch.setattr(semantic_file_search, "resolve_knowledge_base_access_async", resolve_access)

    with pytest.raises(semantic_file_search.SemanticFileMemoryIndexUnavailableError) as excinfo:
        await semantic_file_search.search_semantic_file_memories(
            "semantic memory",
            scope_user_id="agent_general",
            root=root,
            config=config,
            runtime_paths=runtime_paths_for(config),
            search_config=config.memory.search,
            limit=5,
        )

    assert refresh_scheduler.scheduled
    # Plain warm-up carries no degradation cause.
    assert excinfo.value.degraded_reason is None


@pytest.mark.asyncio
async def test_semantic_memory_cold_failed_index_carries_classified_cause(
    storage_path: Path,
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cold index kept unpublished by an embedder failure surfaces the classified cause."""
    root = storage_path / "memory-root"
    memory_file = root / "memory" / "2026-06-02.md"
    memory_file.parent.mkdir(parents=True)
    memory_file.write_text("Serialized semantic memory.\n", encoding="utf-8")

    def list_files(*_args: object, **_kwargs: object) -> list[Path]:
        return [memory_file.resolve()]

    async def resolve_access(*_args: object, **_kwargs: object) -> KnowledgeBaseAccessResolution:
        return KnowledgeBaseAccessResolution(
            knowledge=None,
            availability=KnowledgeAvailability.REFRESH_FAILED,
            last_error=(
                "Indexed 0 of 1 managed knowledge files (first error: embedder authentication failed (HTTP 401))"
            ),
        )

    monkeypatch.setattr(semantic_file_search, "list_knowledge_files", list_files)
    monkeypatch.setattr(semantic_file_search, "resolve_knowledge_base_access_async", resolve_access)

    with pytest.raises(semantic_file_search.SemanticFileMemoryIndexUnavailableError) as excinfo:
        await semantic_file_search.search_semantic_file_memories(
            "semantic memory",
            scope_user_id="agent_general",
            root=root,
            config=config,
            runtime_paths=runtime_paths_for(config),
            search_config=config.memory.search,
            limit=5,
        )

    assert excinfo.value.degraded_reason == "embedder authentication failed (HTTP 401)"


@pytest.mark.asyncio
async def test_file_backend_add_and_list_memories(storage_path: Path, config: Config) -> None:

    await add_agent_memory("User prefers concise responses", "general", config)

    results = await list_all_agent_memories("general", config)
    assert len(results) == 1
    assert results[0]["memory"] == "User prefers concise responses"
    assert results[0]["id"].startswith("m_")

    memory_file = agent_workspace_root_path(storage_path, "general") / "MEMORY.md"
    assert memory_file.exists()
    assert "User prefers concise responses" in memory_file.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_file_backend_lists_unstructured_daily_memory_lines(storage_path: Path, config: Config) -> None:

    workspace = agent_workspace_root_path(storage_path, "general")
    daily_file = workspace / "memory" / "2026-06-13.md"
    daily_file.parent.mkdir(parents=True, exist_ok=True)
    daily_file.write_text(
        "# Daily notes\n\nBas prefers repo-grounded answers.\n- [id=m_existing] Structured daily note.\n",
        encoding="utf-8",
    )

    results = await list_all_agent_memories("general", config)

    assert [result["memory"] for result in results] == [
        "Structured daily note.",
        "Bas prefers repo-grounded answers.",
    ]
    assert [result["id"] for result in results] == [
        "m_existing",
        "file:memory/2026-06-13.md:3",
    ]


@pytest.mark.parametrize(
    "line",
    [
        "- [id= raw id ]\t first   second \N{NO-BREAK SPACE}",
        "- [id=foo] \t \n\n",
        "- [id=foo]\n",
        "- [id=foo]",
        "- [id=foo]\n text \r next \n",
        "- [id=foo] text \n next",
        "  - [id=foo] indented  ",
        "- [id=] empty id",
        "- [id=foo] " + "x" * 7600 + "\t ",
    ],
)
def test_file_memory_entry_pattern_preserves_legacy_captures(line: str) -> None:
    legacy = re.compile(r"^- \[id=(?P<id>[^\]]+)\]\s*(?P<memory>.+?)\s*$")
    # The backend strips its lines, but the team-memory migration does not.
    for snippet in (line, line.strip()):
        expected = legacy.match(snippet)
        actual = FILE_MEMORY_ENTRY_PATTERN.match(snippet)
        assert ((actual.regs, actual.groupdict()) if actual else None) == (
            (expected.regs, expected.groupdict()) if expected else None
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [2, 3, 100])
async def test_file_backend_lists_in_one_off_loop_scan(
    storage_path: Path,
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
) -> None:
    workspace = agent_workspace_root_path(storage_path, "general")
    daily = workspace / "memory"
    daily.mkdir(parents=True)
    (workspace / "MEMORY.md").write_text("Curated text\n  - [id=one] Same fact\n", encoding="utf-8")
    (daily / "a.md").write_text(" SAME\tFACT \nFirst raw note\n\n# Heading\n", encoding="utf-8")
    (daily / "b.md").write_text(
        "first  RAW note\n- [id=two] Same fact\n- [id= ] ignored\n- [id=empty]  \nSecond raw note\n",
        encoding="utf-8",
    )
    loop_thread = threading.get_ident()
    reader = file_backend_module.read_scope_memory_files
    normalize = file_backend_module._normalize_memory_text_for_dedup
    reads: list[int] = []
    dedup_threads: list[int] = []

    def read(root: Path) -> list[file_backend_module._ScopeMemoryFile]:
        reads.append(threading.get_ident())
        return reader(root)

    def normalize_off_loop(text: str) -> str:
        dedup_threads.append(threading.get_ident())
        return normalize(text)

    monkeypatch.setattr(file_backend_module, "read_scope_memory_files", read)
    monkeypatch.setattr(file_backend_module, "_normalize_memory_text_for_dedup", normalize_off_loop)

    results = await list_all_agent_memories("general", config, limit=limit)

    assert [(result["id"], result["memory"], result["metadata"]) for result in results] == [
        ("one", "Same fact", {"source_file": "MEMORY.md", "line": 2}),
        ("two", "Same fact", {"source_file": "memory/b.md", "line": 2}),
        ("file:memory/a.md:2", "First raw note", {"source_file": "memory/a.md", "line": 2}),
        ("file:memory/b.md:4", "- [id=empty]", {"source_file": "memory/b.md", "line": 4}),
        ("file:memory/b.md:5", "Second raw note", {"source_file": "memory/b.md", "line": 5}),
    ][:limit]
    assert len(reads) == 1
    assert reads[0] != loop_thread
    assert dedup_threads == [reads[0]] * {2: 0, 3: 4, 100: 7}[limit]


@pytest.mark.asyncio
async def test_file_backend_list_all_skips_unstructured_entrypoint_lines(
    storage_path: Path,
    config: Config,
) -> None:

    workspace = agent_workspace_root_path(storage_path, "general")
    memory_file = workspace / "MEMORY.md"
    memory_file.parent.mkdir(parents=True, exist_ok=True)
    memory_file.write_text(
        "# Memory\n\nCurated raw entrypoint line.\n- [id=m_existing] Structured entrypoint note.\n",
        encoding="utf-8",
    )
    daily_file = workspace / "memory" / "2026-06-13.md"
    daily_file.parent.mkdir(parents=True, exist_ok=True)
    daily_file.write_text("Daily raw note.\n", encoding="utf-8")

    results = await list_all_agent_memories("general", config)

    assert [result["memory"] for result in results] == [
        "Structured entrypoint note.",
        "Daily raw note.",
    ]


@pytest.mark.asyncio
async def test_file_backend_user_scoped_workers_share_agent_memory_across_requesters(
    storage_path: Path,
    config: Config,
) -> None:
    """Requester-scoped workers still share one durable agent memory root."""
    config.agents["general"].worker_scope = "user"

    alice_identity = _identity("alice")
    bob_identity = _identity("bob")

    with detached_tool_scope(alice_identity):
        await add_agent_memory("Alice-authored shared agent memory", "general", config)
        alice_results = await search_agent_memories("Alice-authored shared", "general", config, limit=5)
        alice_parts = await build_memory_prompt_parts("What do you remember?", "general", config)

    with detached_tool_scope(bob_identity):
        bob_results = await search_agent_memories("Alice-authored shared", "general", config, limit=5)
        bob_parts = await build_memory_prompt_parts("What do you remember?", "general", config)

    assert any(result.get("memory") == "Alice-authored shared agent memory" for result in alice_results)
    assert any(result.get("memory") == "Alice-authored shared agent memory" for result in bob_results)
    assert "Alice-authored shared agent memory" in alice_parts.session_preamble
    assert "Alice-authored shared agent memory" in bob_parts.session_preamble

    memory_file = agent_workspace_root_path(storage_path, "general") / "MEMORY.md"
    assert memory_file.exists()


@pytest.mark.asyncio
async def test_user_scoped_worker_prompt_reads_daily_memory(
    config: Config,
) -> None:
    config.agents["general"].worker_scope = "user"

    alice_identity = _identity("alice")

    with detached_tool_scope(alice_identity):
        append_agent_daily_memory("Worker daily note", "general", config)
        prompt_parts = await build_memory_prompt_parts("daily note", "general", config)

    assert "Worker daily note" in prompt_parts.transient_turn_context


@pytest.mark.asyncio
async def test_file_backend_worker_scope_workspace_file_memory_uses_workspace_root(
    storage_path: Path,
    config: Config,
    build_private_template_dir: Callable[..., Path],
) -> None:
    template_dir = build_private_template_dir(
        files={
            "SOUL.md": "Template soul.\n",
            "MEMORY.md": "# Memory\n",
            "memory/notes.md": "Private note.\n",
        },
    )
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir=str(template_dir),
        context_files=["SOUL.md"],
    )

    alice_identity = _identity("alice")
    bob_identity = _identity("bob")

    with detached_tool_scope(alice_identity):
        await add_agent_memory("Alice workspace memory", "general", config)
        alice_results = await search_agent_memories("Alice workspace", "general", config, limit=5)

    with detached_tool_scope(bob_identity):
        bob_results = await search_agent_memories("Alice workspace", "general", config, limit=5)

    assert any(result.get("memory") == "Alice workspace memory" for result in alice_results)
    assert not any(result.get("memory") == "Alice workspace memory" for result in bob_results)

    alice_worker_key = resolve_worker_key("user", alice_identity)
    assert alice_worker_key is not None
    alice_memory_file = (
        private_instance_scope_root_path(storage_path, alice_worker_key) / "general" / "mind_data" / "MEMORY.md"
    )
    assert alice_memory_file.exists()
    assert "Alice workspace memory" in alice_memory_file.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_file_backend_semantic_search_reads_daily_memory_root(storage_path: Path, config: Config) -> None:
    config.memory.search.mode = "semantic"

    workspace = agent_workspace_root_path(storage_path, "general")
    (workspace / "memory").mkdir(parents=True)
    (workspace / "memory" / "2026-06-02.md").write_text("Bas prefers small precise plans.\n", encoding="utf-8")
    (workspace / "MEMORY.md").write_text("Entrypoint should not be indexed by default.\n", encoding="utf-8")

    with patch("mindroom.memory.file_backend.search_semantic_file_memories") as semantic_search:
        semantic_search.return_value = [
            {
                "id": "semantic:memory/2026-06-02.md:0",
                "memory": "Bas prefers small precise plans.",
                "user_id": "agent_general",
                "score": 1.0,
                "metadata": {"source_file": "memory/2026-06-02.md", "semantic": True, "search_mode": "semantic"},
            },
        ]

        results = await search_agent_memories("precise planning", "general", config, limit=5)

    assert results[0]["memory"] == "Bas prefers small precise plans."
    semantic_search.assert_called_once()
    assert semantic_search.call_args.kwargs["limit"] == 5
    assert semantic_search.call_args.kwargs["root"] == workspace


@pytest.mark.asyncio
async def test_semantic_search_ids_are_read_only_crud_locators(config: Config) -> None:
    """A semantic result ID must not be advertised as a round-trippable CRUD ID."""
    config.memory.search.mode = "semantic"
    semantic_id = "semantic:memory/notes.md:1"

    with patch(
        "mindroom.memory.file_backend.search_semantic_file_memories",
        return_value=[
            {
                "id": semantic_id,
                "memory": "Read-only semantic match.",
                "user_id": "agent_general",
                "score": 1.0,
                "metadata": {"source_file": "memory/notes.md", "semantic": True, "search_mode": "semantic"},
            },
        ],
    ):
        results = await search_agent_memories("semantic match", "general", config, limit=5)

    assert results[0]["id"] == semantic_id
    assert await get_agent_memory(semantic_id, "general", config) is None
    with pytest.raises(MemoryNotFoundError):
        await update_agent_memory(semantic_id, "replacement", "general", config)
    with pytest.raises(MemoryNotFoundError):
        await delete_agent_memory(semantic_id, "general", config)


@pytest.mark.asyncio
async def test_keyword_search_uses_fixed_memory_corpus_not_semantic_include_patterns(
    storage_path: Path,
    config: Config,
) -> None:
    """Keyword mode searches MEMORY.md and memory/**/*.md regardless of semantic includes."""
    config.memory.search.mode = "keyword"
    config.memory.search.include = ["notes/**/*.md"]
    workspace = agent_workspace_root_path(storage_path, "general")
    notes_file = workspace / "notes" / "custom.md"
    memory_file = workspace / "memory" / "daily.md"
    notes_file.parent.mkdir(parents=True)
    memory_file.parent.mkdir(parents=True)
    notes_file.write_text("customincludeuniquemarker\n", encoding="utf-8")
    memory_file.write_text("fixedkeyworduniquemarker\n", encoding="utf-8")

    custom_results = await search_agent_memories("customincludeuniquemarker", "general", config)
    memory_results = await search_agent_memories("fixedkeyworduniquemarker", "general", config)

    assert custom_results == []
    assert [result["memory"] for result in memory_results] == ["fixedkeyworduniquemarker"]


@pytest.mark.asyncio
async def test_file_backend_semantic_search_falls_back_to_keyword_on_index_error(
    config: Config,
) -> None:
    config.memory.search.mode = "semantic"

    await add_agent_memory("Keyword fallback memory", "general", config)

    with patch(
        "mindroom.memory.file_backend.search_semantic_file_memories",
        side_effect=RuntimeError("embedder offline"),
    ):
        outcome = await public_search_agent_memories(
            "Keyword fallback",
            "general",
            config,
            runtime_paths_for(config),
            5,
            current_execution_identity(),
        )

    assert outcome.degraded_reason == "semantic memory search failed (RuntimeError)"
    assert any(result.get("memory") == "Keyword fallback memory" for result in outcome.results)
    assert all((result.get("metadata") or {}).get("search_mode") == "keyword" for result in outcome.results)


@pytest.mark.asyncio
async def test_file_backend_cold_failed_index_degrades_instead_of_healthy_fallback(
    storage_path: Path,
    config: Config,
) -> None:
    """A never-built index kept down by an auth failure is not a healthy keyword fallback."""
    config.memory.search.mode = "semantic"
    config.memory.search.include = ["notes/**/*.md"]

    await add_agent_memory("Keyword fallback memory", "general", config)
    custom_note = agent_workspace_root_path(storage_path, "general") / "notes" / "custom.md"
    custom_note.parent.mkdir(parents=True)
    custom_note.write_text("Custom semantic-only path.\n", encoding="utf-8")

    with patch(
        "mindroom.memory.file_backend.search_semantic_file_memories",
        side_effect=semantic_file_search.SemanticFileMemoryIndexUnavailableError(
            "Semantic file-memory index is not ready",
            degraded_reason="embedder authentication failed (HTTP 401)",
        ),
    ):
        outcome = await public_search_agent_memories(
            "Keyword fallback",
            "general",
            config,
            runtime_paths_for(config),
            5,
            current_execution_identity(),
        )

    assert outcome.degraded_reason == "embedder authentication failed (HTTP 401)"
    assert any(result.get("memory") == "Keyword fallback memory" for result in outcome.results)
    assert all(result.get("memory") != "Custom semantic-only path." for result in outcome.results)


@pytest.mark.asyncio
async def test_prompt_parts_carry_degradation_notice_with_keyword_matches(
    config: Config,
) -> None:
    """Automatic prompt assembly keeps both the notice and the keyword fallback context."""
    config.memory.search.mode = "semantic"

    await add_agent_memory("Keyword fallback memory", "general", config)

    with patch(
        "mindroom.memory.file_backend.search_semantic_file_memories",
        side_effect=RuntimeError("embedder offline"),
    ):
        prompt_parts = await public_build_memory_prompt_parts(
            "Keyword fallback",
            "general",
            config,
            runtime_paths_for(config),
        )

    assert "Semantic memory search is unavailable this turn" in prompt_parts.transient_turn_context
    assert "semantic memory search failed (RuntimeError)" in prompt_parts.transient_turn_context
    assert "Keyword fallback memory" in prompt_parts.transient_turn_context


_GARDEN_QUERY = "garden shed roof copper"
# Keyword scores 1.0, 0.75, 0.5 and 0.25 for the query: score-gap selection would keep only the first.
_GARDEN_MEMORIES = ("garden shed roof copper", "garden shed roof", "garden shed", "garden")


def _injected(prompt_parts: MemoryPromptParts, candidates: Sequence[str]) -> list[str]:
    """Return the candidate memories the per-turn context injects, in its order."""
    lines = [line.removeprefix("- ") for line in prompt_parts.transient_turn_context.splitlines()]
    return [line for line in lines if line in candidates]


def _semantic_index(monkeypatch: pytest.MonkeyPatch, scored: Sequence[tuple[str, float]] | None) -> list[int]:
    """Serve the agent's semantic file-memory index from `scored` (memory, cosine) pairs; None keeps it cold.

    Returns the limit of each index search.
    """
    limits: list[int] = []

    class FakeKnowledge:
        async def asearch(self, _query: str, limit: int) -> list[SearchHit]:
            limits.append(limit)
            return [
                SearchHit(content=memory, meta_data={"source_path": "memory/notes.md", DISTANCE_KEY: 1.0 - score})
                for memory, score in (scored or [])[:limit]
            ]

    async def resolve_access(*_args: object, **_kwargs: object) -> object:
        if scored is None:
            return SimpleNamespace(knowledge=None, availability=KnowledgeAvailability.INITIALIZING, last_error=None)
        return SimpleNamespace(knowledge=FakeKnowledge(), availability=KnowledgeAvailability.READY)

    monkeypatch.setattr(semantic_file_search, "list_knowledge_files", lambda *_args: [Path("memory/notes.md")])
    monkeypatch.setattr(semantic_file_search, "resolve_knowledge_base_access_async", resolve_access)
    return limits


@pytest.mark.asyncio
@pytest.mark.parametrize(("global_mode", "agent_mode"), [("keyword", None), ("semantic", "keyword")])
async def test_keyword_recall_searches_three_and_injects_them_all(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    global_mode: str,
    agent_mode: str | None,
) -> None:
    """Keyword file memory, set globally or for the agent, keeps the top-3 recall without score-gap selection."""
    config.memory.search.mode = global_mode
    if agent_mode is not None:
        config.agents["general"].memory_search = AgentMemorySearchConfig(mode=agent_mode)
    for memory in _GARDEN_MEMORIES:
        await add_agent_memory(memory, "general", config)
    index_limits = _semantic_index(monkeypatch, [("unused semantic hit", 0.9)])

    prompt_parts = await build_memory_prompt_parts(_GARDEN_QUERY, "general", config)

    assert index_limits == []
    assert _injected(prompt_parts, _GARDEN_MEMORIES) == list(_GARDEN_MEMORIES[:3])


@pytest.mark.asyncio
@pytest.mark.parametrize(("global_mode", "agent_mode"), [("semantic", None), ("keyword", "semantic")])
async def test_per_turn_recall_uses_gap_selection(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    global_mode: str,
    agent_mode: str | None,
) -> None:
    """Semantic file memory, set globally or for the agent, over-fetches and keeps the hits close to the best one."""
    config.memory.search.mode = global_mode
    if agent_mode is not None:
        config.agents["general"].memory_search = AgentMemorySearchConfig(mode=agent_mode)
    scored = [("The shed is painted green", 0.90), ("The shed roof is copper", 0.87), ("Pixel eats kibble", 0.60)]
    index_limits = _semantic_index(monkeypatch, scored)

    prompt_parts = await build_memory_prompt_parts("Tell me about the shed", "general", config)

    assert index_limits == [20]
    assert _injected(prompt_parts, [memory for memory, _score in scored]) == [memory for memory, _ in scored[:2]]


@pytest.mark.asyncio
async def test_cold_index_keyword_fallback_keeps_top_three(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """While the semantic index is cold, the keyword fallback injects its top 3, even a hit over the token budget."""
    config.memory.search.mode = "semantic"
    long_memory = f"{_GARDEN_MEMORIES[0]} {' '.join(['notes'] * 900)}"
    memories = (long_memory, *_GARDEN_MEMORIES[1:])
    for memory in memories:
        await add_agent_memory(memory, "general", config)
    _semantic_index(monkeypatch, None)

    prompt_parts = await build_memory_prompt_parts(_GARDEN_QUERY, "general", config)

    assert _injected(prompt_parts, memories) == list(memories[:3])


@pytest.mark.asyncio
async def test_team_keyword_hit_cannot_suppress_semantic_hits(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Team keyword hits follow the gap-selected semantic hits, scored on their own scale, without displacing them."""
    config.memory.search.mode = "semantic"
    config.teams = {"shared_team": MockTeamConfig(agents=["general", "calculator"])}
    team_memory = "Team note about the garden shed"
    await store_conversation_memory(team_memory, ["general", "calculator"], "session-team", config)
    scored = [("The shed is painted green", 0.80), ("The shed roof is copper", 0.78), ("Pixel eats kibble", 0.60)]
    _semantic_index(monkeypatch, scored)

    prompt_parts = await build_memory_prompt_parts(team_memory, "general", config)

    candidates = [team_memory, *(memory for memory, _score in scored)]
    assert _injected(prompt_parts, candidates) == [scored[0][0], scored[1][0], team_memory]


@pytest.mark.asyncio
async def test_team_keyword_hits_share_the_recall_token_budget(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """A team keyword hit that does not fit the budget the semantic hits left is dropped; smaller ones still follow."""
    load_o200k()
    config.memory.search.mode = "semantic"
    config.teams = {"shared_team": MockTeamConfig(agents=["general", "calculator"])}
    team_memories = (
        f"Team garden shed plan {' '.join(['notes'] * 300)}",
        "Team garden shed key",
        "Team garden shed lock",
    )
    for number, memory in enumerate(team_memories):
        await store_conversation_memory(memory, ["general", "calculator"], f"session-team-{number}", config)
    scored = [(f"The garden shed is green {' '.join(['paint'] * 600)}", 0.80)]
    _semantic_index(monkeypatch, scored)

    prompt_parts = await build_memory_prompt_parts("garden shed", "general", config)

    injected = _injected(prompt_parts, [scored[0][0], *team_memories])
    assert injected[0] == scored[0][0]
    assert team_memories[0] not in injected
    assert sorted(injected[1:]) == sorted(team_memories[1:])


def test_each_added_hit_is_charged_against_the_recall_budget() -> None:
    """Two hits of more than half the budget each: only the first fits."""
    load_o200k()
    half = {"memory": " ".join(["paint"] * 500)}
    assert file_backend_module._add_within_recall_budget([], [half, half]) == [half]


class _StubReranker:
    """Returns fixed ``scores``, after ``delay`` seconds; ``failing`` raises instead."""

    def __init__(self, scores: Sequence[float] = (), *, delay: float = 0.0, failing: bool = False) -> None:
        self.scores = list(scores)
        self.delay = delay
        self.failing = failing
        self.documents: list[list[str]] = []

    async def ascore(self, query: str, documents: Sequence[str]) -> list[float]:
        del query
        self.documents.append(list(documents))
        await asyncio.sleep(self.delay)
        if self.failing:
            msg = "rerank service down"
            raise RuntimeError(msg)
        return self.scores


def _configure_reranker(
    monkeypatch: pytest.MonkeyPatch,
    config: Config,
    settings: dict[str, object] | None,
    reranker: _StubReranker,
) -> None:
    """Configure the root reranker as a config file would set it, served by ``reranker`` whatever the settings."""
    config.reranker = None if settings is None else TypeAdapter(RerankerConfig).validate_python(settings)
    monkeypatch.setattr(file_backend_module, "configured_reranker", lambda _config, _runtime_paths: reranker)


#: A reranker with the default 0.5 threshold.
_COHERE: dict[str, object] = {"provider": "cohere", "model": "rerank-v3.5"}
# Hybrid scores the 0.05 gap keeps both of.
_SHED_MEMORIES = [("The shed is painted green", 0.90), ("The shed roof is copper", 0.89)]
_SHED_TEXTS = [memory for memory, _score in _SHED_MEMORIES]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("global_rerank", "agent_rerank", "reranked"),
    [(True, None, True), (False, True, True), (True, False, False), (False, None, False)],
)
async def test_recall_uses_reranker_when_enabled(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    global_rerank: bool,
    agent_rerank: bool | None,
    reranked: bool,
) -> None:
    """With `rerank` set, globally or for the agent, recall keeps the hits the reranker scores at its threshold."""
    config.memory.search.mode = "semantic"
    config.memory.search.rerank = global_rerank
    config.agents["general"].memory_search = AgentMemorySearchConfig(rerank=agent_rerank)
    reranker = _StubReranker([0.9, 0.4])
    _configure_reranker(monkeypatch, config, _COHERE, reranker)
    index_limits = _semantic_index(monkeypatch, _SHED_MEMORIES)

    prompt_parts = await build_memory_prompt_parts("Tell me about the shed", "general", config)

    assert index_limits == [20]
    assert reranker.documents == ([_SHED_TEXTS] if reranked else [])
    assert _injected(prompt_parts, _SHED_TEXTS) == (_SHED_TEXTS[:1] if reranked else _SHED_TEXTS)


_OTHER_RERANKERS = [
    _COHERE,
    {"provider": "vertex_ai", "model": "semantic-ranker-default@latest"},
    {"provider": "sentence_transformers", "model": "BAAI/bge-reranker-v2-m3"},
    None,
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "reranked"),
    [({"provider": "typesafe"}, True), ({"provider": "openai_decisions"}, True)]
    + [(settings, False) for settings in _OTHER_RERANKERS],
)
async def test_recall_reranks_by_default_only_for_a_passing_provider(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, object] | None,
    reranked: bool,
) -> None:
    """With `rerank` unset, a judgment reranker reranks recall and keeps the hits it scores at least 0.3.

    Any other reranker, or none, leaves recall to the hybrid selection.
    """
    config.memory.search.mode = "semantic"
    reranker = _StubReranker([0.9, 0.2])
    _configure_reranker(monkeypatch, config, settings, reranker)
    _semantic_index(monkeypatch, _SHED_MEMORIES)

    prompt_parts = await build_memory_prompt_parts("Tell me about the shed", "general", config)

    assert reranker.documents == ([_SHED_TEXTS] if reranked else [])
    assert _injected(prompt_parts, _SHED_TEXTS) == (_SHED_TEXTS[:1] if reranked else _SHED_TEXTS)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("global_rerank", "agent_rerank", "provider", "reranked"),
    [
        (False, None, "typesafe", False),
        (None, False, "openai_decisions", False),
        (False, True, "typesafe", True),
        (None, True, "cohere", True),
    ],
)
async def test_explicit_rerank_setting_overrides_the_provider_default(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    global_rerank: bool | None,
    agent_rerank: bool | None,
    provider: str,
    reranked: bool,
) -> None:
    """An explicit `rerank`, globally or for the agent, wins over the default the reranker's provider gives."""
    config.memory.search.mode = "semantic"
    config.memory.search.rerank = global_rerank
    config.agents["general"].memory_search = AgentMemorySearchConfig(rerank=agent_rerank)
    reranker = _StubReranker([0.9, 0.2])
    _configure_reranker(monkeypatch, config, _COHERE if provider == "cohere" else {"provider": provider}, reranker)
    _semantic_index(monkeypatch, _SHED_MEMORIES)

    await build_memory_prompt_parts("Tell me about the shed", "general", config)

    assert bool(reranker.documents) == reranked


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("threshold", "kept"),
    [(None, 2), (0.8, 1)],
)
async def test_judgment_reranker_recall_threshold(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    threshold: float | None,
    kept: int,
) -> None:
    """A judgment reranker's recall threshold is 0.3 when unset, and an explicitly set threshold is honored."""
    config.memory.search.mode = "semantic"
    config.memory.search.rerank = True
    settings: dict[str, object] = {"provider": "typesafe"}
    if threshold is not None:
        settings["threshold"] = threshold
    _configure_reranker(monkeypatch, config, settings, _StubReranker([0.9, 0.35]))
    _semantic_index(monkeypatch, _SHED_MEMORIES)

    prompt_parts = await build_memory_prompt_parts("Tell me about the shed", "general", config)

    assert _injected(prompt_parts, _SHED_TEXTS) == _SHED_TEXTS[:kept]


@pytest.mark.asyncio
@pytest.mark.parametrize("reranker", [_StubReranker(failing=True), _StubReranker([0.9, 0.4], delay=1.0)])
async def test_recall_reranker_failure_matches_hybrid_recall(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    reranker: _StubReranker,
) -> None:
    """A reranker that raises or passes the recall deadline gives exactly the recall it would without reranking."""
    config.memory.search.mode = "semantic"
    _semantic_index(monkeypatch, _SHED_MEMORIES)
    hybrid = await build_memory_prompt_parts("Tell me about the shed", "general", config)
    config.memory.search.rerank = True
    _configure_reranker(monkeypatch, config, _COHERE, reranker)
    monkeypatch.setattr(file_backend_module, "_RECALL_RERANK_DEADLINE_SECONDS", 0.05)

    reranked = await build_memory_prompt_parts("Tell me about the shed", "general", config)

    assert reranker.documents
    assert reranked == hybrid
    assert _injected(reranked, _SHED_TEXTS) == _SHED_TEXTS


@pytest.mark.asyncio
async def test_a_stuck_reranker_build_holds_up_no_recall(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """A build that outlasts the deadline, such as a first sentence-transformers install, holds up no recall.

    It runs on the reranker's own thread, so the default executor, here one worker, still serves team memory; a second
    recall while it runs starts no second build. Both recalls give the hybrid recall within the deadline.
    """
    config.memory.search.mode = "semantic"
    config.teams = {"shared_team": MockTeamConfig(agents=["general", "calculator"])}
    team_memory = "Team note about the shed"
    await store_conversation_memory(team_memory, ["general", "calculator"], "session-team", config)
    _semantic_index(monkeypatch, _SHED_MEMORIES)
    hybrid = await build_memory_prompt_parts(team_memory, "general", config)
    assert team_memory in _injected(hybrid, [team_memory])
    config.memory.search.rerank = True
    config.reranker = KnowledgeRerankerConfig(provider="sentence_transformers", model="local-model")
    release = threading.Event()
    builds: list[str] = []

    def stuck_build(
        reranker_config: KnowledgeRerankerConfig,
        _runtime_paths: object,
    ) -> _StubReranker:
        builds.append(reranker_config.model)
        release.wait(timeout=10)
        return _StubReranker([0.9, 0.4])

    monkeypatch.setattr(rerank_module, "_create_reranker", stuck_build)
    monkeypatch.setattr(file_backend_module, "_RECALL_RERANK_DEADLINE_SECONDS", 0.05)
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
    try:
        for _turn in range(2):
            started = time.monotonic()
            reranked = await build_memory_prompt_parts(team_memory, "general", config)
            assert time.monotonic() - started < 2
            assert reranked == hybrid
    finally:
        release.set()

    assert builds == ["local-model"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scores",
    [[0.9], [0.9, 0.4, 0.3], [math.nan, 0.4], [math.inf, 0.4], [1.5, 0.4], [0.9, -0.2]],
)
async def test_recall_keeps_hybrid_recall_for_invalid_reranker_scores(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    scores: list[float],
) -> None:
    """A wrong score count, NaN, +inf or a finite score outside [0, 1] gives exactly the hybrid recall."""
    config.memory.search.mode = "semantic"
    _semantic_index(monkeypatch, _SHED_MEMORIES)
    hybrid = await build_memory_prompt_parts("Tell me about the shed", "general", config)
    config.memory.search.rerank = True
    _configure_reranker(monkeypatch, config, _COHERE, _StubReranker(scores))

    assert await build_memory_prompt_parts("Tell me about the shed", "general", config) == hybrid


@pytest.mark.asyncio
async def test_recall_injects_nothing_when_every_hit_is_below_the_threshold(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The configured threshold, not the 0.5 default, decides; with every hit below it no memory block is added."""
    config.memory.search.mode = "semantic"
    config.memory.search.rerank = True
    _semantic_index(monkeypatch, _SHED_MEMORIES)
    _configure_reranker(monkeypatch, config, {**_COHERE, "threshold": 0.95}, _StubReranker([0.9, 0.4]))

    prompt_parts = await build_memory_prompt_parts("Tell me about the shed", "general", config)

    assert prompt_parts.transient_turn_context == ""


@pytest.mark.asyncio
async def test_memory_search_reranks_twenty_candidates(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """An asked-for memory search with reranking fetches 20 candidates and returns the best `limit` by its scores."""
    config.memory.search.mode = "semantic"
    config.memory.search.rerank = True
    _configure_reranker(monkeypatch, config, _COHERE, _StubReranker([0.1, 0.3, 0.9]))
    scored = [("The shed is painted green", 0.9), ("The shed roof is copper", 0.8), ("Pixel eats kibble", 0.7)]
    index_limits = _semantic_index(monkeypatch, scored)

    results = await search_agent_memories("shed", "general", config, limit=2)

    assert index_limits == [20]
    assert [(result["memory"], result["score"]) for result in results] == [
        ("Pixel eats kibble", 0.9),
        ("The shed roof is copper", 0.3),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", [False, True])
async def test_reranked_memory_search_above_twenty_returns_its_whole_limit(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    failing: bool,
) -> None:
    """A default-reranked search for more than 20 fetches its `limit`, reranked or, when reranking fails, hybrid."""
    config.memory.search.mode = "semantic"
    scored = [(f"Shed note {index}", 0.9 - index / 100) for index in range(30)]
    reranker = _StubReranker([index / 100 for index in range(30)], failing=failing)
    _configure_reranker(monkeypatch, config, {"provider": "typesafe"}, reranker)
    index_limits = _semantic_index(monkeypatch, scored)

    results = await search_agent_memories("shed", "general", config, limit=30)

    memories = [memory for memory, _score in scored]
    assert index_limits == [30]
    assert reranker.documents == [memories]
    assert [result["memory"] for result in results] == (memories if failing else memories[::-1])


@pytest.mark.asyncio
async def test_file_backend_add_schedules_semantic_refresh_when_semantic_search_enabled(
    config: Config,
    refresh_scheduler: RecordingRefreshScheduler,
) -> None:
    config.memory.search.mode = "semantic"
    config.agents["general"].private = AgentPrivateConfig(per="user", root="mind_data")
    identity = _identity("alice")

    with detached_tool_scope(identity):
        await add_agent_memory("Semantic refresh memory", "general", config)

    [scheduled] = refresh_scheduler.scheduled
    assert scheduled.runtime_paths == runtime_paths_for(config)
    assert scheduled.execution_identity == identity
    scheduled_path = scheduled.config.knowledge_bases[scheduled.base_id].path
    assert "private_instances" in scheduled_path
    assert scheduled_path.endswith("mind_data")


@pytest.mark.asyncio
async def test_file_backend_update_and_delete_schedule_semantic_refresh_when_semantic_search_enabled(
    config: Config,
    refresh_scheduler: RecordingRefreshScheduler,
) -> None:
    config.memory.search.mode = "semantic"

    await add_agent_memory("Original semantic memory", "general", config)
    memory_id = (await list_all_agent_memories("general", config))[0]["id"]

    refresh_scheduler.scheduled.clear()
    await update_agent_memory(memory_id, "Updated semantic memory", "general", config)
    assert len(refresh_scheduler.scheduled) == 1

    refresh_scheduler.scheduled.clear()
    await delete_agent_memory(memory_id, "general", config)
    assert len(refresh_scheduler.scheduled) == 1


@pytest.mark.asyncio
async def test_file_backend_store_conversation_memory_schedules_semantic_refresh_when_semantic_search_enabled(
    storage_path: Path,
    config: Config,
    refresh_scheduler: RecordingRefreshScheduler,
) -> None:
    config.memory.search.mode = "semantic"

    await store_conversation_memory(
        "Conversation semantic memory",
        "general",
        "session-general",
        config,
    )

    workspace = agent_workspace_root_path(storage_path, "general")
    [scheduled] = refresh_scheduler.scheduled
    assert scheduled.config.knowledge_bases[scheduled.base_id].path == str(workspace.resolve())


@pytest.mark.asyncio
async def test_file_backend_add_skips_semantic_refresh_when_search_mode_is_keyword(
    config: Config,
    refresh_scheduler: RecordingRefreshScheduler,
) -> None:
    config.memory.search.mode = "keyword"

    await add_agent_memory("Keyword mode memory", "general", config)

    assert refresh_scheduler.scheduled == []


@pytest.mark.asyncio
async def test_file_backend_private_semantic_search_uses_requester_root(
    config: Config,
    build_private_template_dir: Callable[..., Path],
) -> None:
    template_dir = build_private_template_dir(
        files={"MEMORY.md": "# Memory\n", "memory/notes.md": "Alice private semantic note.\n"},
    )
    config.memory.search.mode = "semantic"
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir=str(template_dir),
    )
    identity = _identity("alice")

    with (
        detached_tool_scope(identity),
        patch(
            "mindroom.memory.file_backend.search_semantic_file_memories",
        ) as semantic_search,
    ):
        semantic_search.return_value = [
            {
                "id": "semantic:memory/notes.md:0",
                "memory": "Alice private semantic note.",
                "user_id": "agent_general",
                "score": 1.0,
                "metadata": {"source_file": "memory/notes.md", "semantic": True, "search_mode": "semantic"},
            },
        ]
        results = await search_agent_memories("private semantic", "general", config, limit=5)

    assert results[0]["memory"] == "Alice private semantic note."
    root = semantic_search.call_args.kwargs["root"]
    assert "private_instances" in str(root)
    assert str(root).endswith("mind_data")
    assert semantic_search.call_args.kwargs["execution_identity"] == identity


@pytest.mark.asyncio
async def test_private_template_file_memory_is_visible_on_first_prompt(
    storage_path: Path,
    config: Config,
    build_private_template_dir: Callable[..., Path],
) -> None:
    template_dir = build_private_template_dir(
        files={
            "MEMORY.md": "# Memory\nFirst-turn memory.\n",
            "memory/notes.md": "Private note.\n",
        },
    )
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir=str(template_dir),
    )

    identity = _identity("alice")

    with detached_tool_scope(identity):
        prompt_parts = await build_memory_prompt_parts(
            "What do you remember?",
            "general",
            config,
        )
        note_results = await search_agent_memories("Private note", "general", config, limit=5)

    worker_key = resolve_worker_key("user", identity)
    assert worker_key is not None
    memory_file = private_instance_scope_root_path(storage_path, worker_key) / "general" / "mind_data" / "MEMORY.md"
    assert memory_file.exists()
    assert "First-turn memory." in prompt_parts.session_preamble
    assert any(result.get("memory") == "Private note." for result in note_results)


@pytest.mark.asyncio
async def test_private_file_memory_only_reads_memory_files(
    config: Config,
    build_private_template_dir: Callable[..., Path],
) -> None:
    template_dir = build_private_template_dir(
        files={
            "SOUL.md": "Template soul secret.\n",
            "MEMORY.md": "# Memory\n",
            "docs/runbook.md": "Runbook secret.\n",
            "memory/notes.md": "Private note.\n",
        },
    )
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir=str(template_dir),
        context_files=["SOUL.md"],
    )

    identity = _identity("alice")

    with detached_tool_scope(identity):
        soul_results = await search_agent_memories("Template soul", "general", config, limit=5)
        runbook_results = await search_agent_memories("Runbook secret", "general", config, limit=5)
        note_results = await search_agent_memories("Private note", "general", config, limit=5)
        prompt_parts = await build_memory_prompt_parts(
            "What should I remember about the runbook and private note?",
            "general",
            config,
        )

    assert not any(result.get("memory") == "Template soul secret." for result in soul_results)
    assert not any(result.get("memory") == "Runbook secret." for result in runbook_results)
    assert any(result.get("memory") == "Private note." for result in note_results)
    assert "Private note." in prompt_parts.transient_turn_context
    for prompt_text in (prompt_parts.session_preamble, prompt_parts.transient_turn_context):
        assert "Template soul secret." not in prompt_text
        assert "Runbook secret." not in prompt_text


@pytest.mark.asyncio
async def test_private_file_memory_crud_uses_canonical_private_instance_root(
    storage_path: Path,
    config: Config,
    build_private_template_dir: Callable[..., Path],
) -> None:
    template_dir = build_private_template_dir(
        files={
            "MEMORY.md": "# Memory\n",
            "memory/notes.md": "Private note.\n",
        },
    )
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir=str(template_dir),
    )

    identity = _identity("alice")

    with detached_tool_scope(identity):
        await add_agent_memory("Private CRUD memory", "general", config)
        memory_id = (await list_all_agent_memories("general", config))[0]["id"]

        loaded = await get_agent_memory(memory_id, "general", config)
        assert loaded is not None
        assert loaded["memory"] == "Private CRUD memory"

        await update_agent_memory(memory_id, "Updated private CRUD memory", "general", config)
        updated = await get_agent_memory(memory_id, "general", config)
        assert updated is not None
        assert updated["memory"] == "Updated private CRUD memory"

        await delete_agent_memory(memory_id, "general", config)
        assert await get_agent_memory(memory_id, "general", config) is None

    worker_key = resolve_worker_key("user", identity)
    assert worker_key is not None
    memory_file = private_instance_scope_root_path(storage_path, worker_key) / "general" / "mind_data" / "MEMORY.md"
    assert memory_file.exists()
    assert "Updated private CRUD memory" not in memory_file.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_file_backend_team_conversation_memory_lives_once_in_the_team_store(
    storage_path: Path,
    config: Config,
) -> None:
    """A team turn appends one entry to the team's own MEMORY.md, shared by every requester and member."""
    config.agents["general"].worker_scope = "user"
    config.agents["calculator"].worker_scope = "user"
    config.teams = {"shared_team": MockTeamConfig(agents=["general", "calculator"])}

    alice_identity = _identity("alice", agent_name="team")
    bob_identity = _identity("bob", agent_name="team")

    with detached_tool_scope(alice_identity):
        await store_conversation_memory(
            "Alice-authored shared team memory",
            ["general", "calculator"],
            "session-alice",
            config,
        )
        alice_results = await search_agent_memories("Alice-authored shared team", "general", config, limit=5)

    with detached_tool_scope(bob_identity):
        bob_results = await search_agent_memories("Alice-authored shared team", "calculator", config, limit=5)

    assert [result["memory"] for result in alice_results] == ["Alice-authored shared team memory"]
    assert [result["id"] for result in bob_results] == [result["id"] for result in alice_results]
    team_text = _team_memory_file(storage_path, "team_calculator+general").read_text(encoding="utf-8")
    assert team_text.count("Alice-authored shared team memory") == 1
    for member in ("general", "calculator"):
        assert not (agent_scope_root_path(storage_path / "agent_state", member) / "memory_files").exists()
        assert not (agent_workspace_root_path(storage_path, member) / "MEMORY.md").exists()


@pytest.mark.asyncio
async def test_file_backend_team_conversation_memory_removes_credentials(
    storage_path: Path,
    config: Config,
) -> None:
    """A team keeps each message it answers in MEMORY.md, so credential-like values are removed first."""
    config.teams = {"shared_team": MockTeamConfig(agents=["general", "calculator"])}
    token = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"

    await store_conversation_memory(
        f"Use token {token}\npassword: hunter2\nfor the staging deploy on Friday",
        ["general", "calculator"],
        "session-alice",
        config,
    )

    text = _team_memory_file(storage_path, "team_calculator+general").read_text(encoding="utf-8")
    assert token not in text
    assert "hunter2" not in text
    assert "for the staging deploy on Friday" in text


@pytest.mark.asyncio
async def test_file_backend_mixed_private_team_conversation_memory_is_rejected(
    config: Config,
) -> None:
    """File-backed team memory should reject private team members outright."""
    config.agents["general"].private = AgentPrivateConfig(per="user", root="mind_data")
    config.teams = {"mixed_team": MockTeamConfig(agents=["general", "calculator"])}

    with pytest.raises(
        ValueError,
        match="private agents are only supported in explicit Matrix ad hoc teams with requester identity",
    ):
        await store_conversation_memory(
            "Alice-authored private team memory",
            ["general", "calculator"],
            "session-alice",
            config,
        )


@pytest.mark.asyncio
async def test_file_backend_team_search_reuses_shared_team_scope(
    storage_path: Path,
    config: Config,
) -> None:
    """Every member finds the team's one memory, and a read never creates the team store."""
    config.teams = {"shared_team": MockTeamConfig(agents=["general", "calculator"])}

    assert await search_agent_memories("Team note remains shared", "general", config, limit=5) == []
    assert not (storage_path / "team_memory").exists()

    await store_conversation_memory(
        "Team note remains shared",
        ["general", "calculator"],
        "session-team",
        config,
    )

    general_results = await search_agent_memories("Team note remains shared", "general", config, limit=5)
    calculator_results = await search_agent_memories("Team note remains shared", "calculator", config, limit=5)

    assert [result["memory"] for result in general_results] == ["Team note remains shared"]
    assert [result["id"] for result in calculator_results] == [result["id"] for result in general_results]
    assert general_results[0]["user_id"] == "team_calculator+general"
    assert _team_memory_file(storage_path, "team_calculator+general").exists()


@pytest.mark.asyncio
async def test_file_backend_mixed_private_team_member_crud_is_rejected(
    storage_path: Path,
    config: Config,
) -> None:
    """A member of a configured team with a private agent cannot reach memories by ID."""
    workspace = agent_workspace_root_path(storage_path, "calculator")
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "MEMORY.md").write_text("# Memory\n\nCalculator note.\n", encoding="utf-8")

    config.agents["general"].private = AgentPrivateConfig(per="user", root="mind_data")
    config.teams = {"mixed_team": MockTeamConfig(agents=["general", "calculator"])}

    await add_agent_memory("Calculator workspace note", "calculator", config)
    memory_id = (await list_all_agent_memories("calculator", config))[0]["id"]
    unsupported = "private agents are only supported in explicit Matrix ad hoc teams with requester identity"

    with pytest.raises(ValueError, match=unsupported):
        await get_agent_memory(memory_id, "calculator", config)
    with pytest.raises(ValueError, match=unsupported):
        await update_agent_memory(memory_id, "Updated calculator workspace note", "calculator", config)
    with pytest.raises(ValueError, match=unsupported):
        await delete_agent_memory(memory_id, "calculator", config)

    memory_content = (workspace / "MEMORY.md").read_text(encoding="utf-8")
    assert "Calculator note." in memory_content
    assert "Calculator workspace note" in memory_content


@pytest.mark.asyncio
async def test_file_backend_build_memory_prompt_parts_splits_entrypoint_from_turn_context(
    storage_path: Path,
    config: Config,
) -> None:

    workspace = agent_workspace_root_path(storage_path, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "MEMORY.md").write_text("# Memory\n\nProject uses FastAPI.\n", encoding="utf-8")
    await add_agent_memory("Deployment runbook lives in docs/deploy.md", "general", config)

    prompt_parts = await build_memory_prompt_parts("deployment runbook", "general", config)

    assert f"[File memory: `{workspace / 'MEMORY.md'}` — " in prompt_parts.session_preamble
    assert "Project uses FastAPI." in prompt_parts.session_preamble
    assert "Deployment runbook lives in docs/deploy.md" in prompt_parts.transient_turn_context
    assert "Project uses FastAPI." not in prompt_parts.transient_turn_context


@pytest.mark.asyncio
async def test_file_backend_prompt_preserves_curated_entrypoint_lines_with_structured_memory(
    storage_path: Path,
    config: Config,
) -> None:
    workspace = agent_workspace_root_path(storage_path, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "MEMORY.md").write_text("# Memory\n\nCurated fact.\n- [id=m1] Structured fact.\n", encoding="utf-8")

    prompt_parts = await build_memory_prompt_parts("What should I remember?", "general", config)
    assert "Curated fact." in prompt_parts.session_preamble
    assert "- [id=m1] Structured fact." in prompt_parts.session_preamble


def _cut_marker(memory_path: Path, max_chars: int) -> str:
    return render_prompt_template(
        PROMPT_DEFAULTS["PRELOAD_FILE_CUT_MARKER_TEMPLATE"],
        path=memory_path,
        max_chars=max_chars,
    )


@pytest.mark.asyncio
async def test_file_backend_entrypoint_over_its_limit_keeps_its_first_whole_lines(
    storage_path: Path,
    config: Config,
) -> None:
    """MEMORY.md keeps the first lines that fit, each counted with its newline, then a marker naming the file."""
    config.defaults.max_preload_file_chars = len("# Memory\nCurated fact.\n")
    workspace = agent_workspace_root_path(storage_path, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    memory_path = workspace / "MEMORY.md"
    memory_path.write_text("# Memory\nCurated fact.\n- [id=m1] Oldest entry.\n- [id=m2] Newest entry.\n", "utf-8")

    prompt_parts = await build_memory_prompt_parts("What should I remember?", "general", config)

    marker = _cut_marker(memory_path, config.defaults.max_preload_file_chars)
    assert prompt_parts.session_preamble.endswith(f"\n# Memory\nCurated fact.\n{marker}")
    assert "Oldest entry." not in prompt_parts.session_preamble


@pytest.mark.asyncio
async def test_file_backend_entrypoint_cuts_a_first_line_longer_than_its_limit(
    storage_path: Path,
    config: Config,
) -> None:
    """A first line longer than the limit keeps its first characters, never nothing."""
    config.defaults.max_preload_file_chars = 10
    memory_path = _memory_file(storage_path, "y" * 400 + "\nshort\n")

    prompt_parts = await build_memory_prompt_parts("What should I remember?", "general", config)

    assert prompt_parts.session_preamble.endswith(f"\n{'y' * 10}\n{_cut_marker(memory_path, 10)}")


@pytest.mark.asyncio
async def test_file_backend_entrypoint_preamble_announces_automatic_preload(
    storage_path: Path,
    config: Config,
) -> None:
    """The preamble must tell the agent its MEMORY.md is already inlined, and where it lives."""
    workspace = agent_workspace_root_path(storage_path, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    memory_path = workspace / "MEMORY.md"
    memory_path.write_text("# Memory\nCurated fact.\n", encoding="utf-8")

    prompt_parts = await build_memory_prompt_parts(
        "What should I remember?",
        "general",
        config,
    )

    assert (
        "preloaded every turn; do not re-read what is shown here unless editing or checking for newer/truncated content]"
        in prompt_parts.session_preamble
    )
    assert str(memory_path) in prompt_parts.session_preamble
    assert "prompt limit" not in prompt_parts.session_preamble


@pytest.mark.asyncio
async def test_file_backend_conversation_keeps_its_entrypoint_after_a_memory_is_added(
    storage_path: Path,
    config: Config,
) -> None:
    """An entry added mid-conversation leaves its inlined MEMORY.md unchanged; a deleted line reloads it.

    Only a kept copy tells the agent that newer entries may be missing, and an edited header loads again.
    """
    workspace = agent_workspace_root_path(storage_path, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "MEMORY.md").write_text("# Memory\nCurated fact.\n", encoding="utf-8")

    async def preamble(conversation: ConversationRef | None) -> str:
        prompt_parts = await public_build_memory_prompt_parts(
            "What should I remember?",
            "general",
            config,
            runtime_paths_for(config),
            current_execution_identity(),
            conversation=conversation,
        )
        return prompt_parts.session_preamble

    thread = ConversationRef((None, None), storage_path / "snapshots" / "thread.json")
    other_thread = replace(thread, snapshot=storage_path / "snapshots" / "other-thread.json")
    first = await preamble(thread)
    await add_agent_memory("Added fact.", "general", config)

    assert await preamble(thread) == first
    assert "Added fact." not in first
    assert "Added fact." in await preamble(other_thread)
    assert PROMPT_DEFAULTS["FILE_MEMORY_ENTRYPOINT_KEPT_COPY_NOTICE"] in first
    fresh = await preamble(None)
    assert "Added fact." in fresh
    assert PROMPT_DEFAULTS["FILE_MEMORY_ENTRYPOINT_KEPT_COPY_NOTICE"] not in fresh

    (workspace / "MEMORY.md").write_text("# Memory\n", encoding="utf-8")
    assert "Curated fact." not in await preamble(thread)

    # A prompt override applies through hot reload, so an edited header loads again.
    config.prompts["FILE_MEMORY_ENTRYPOINT_HEADER_TEMPLATE"] = "Edited header for `{memory_path}`."
    assert (await preamble(thread)).startswith("Edited header")


async def _conversation_preamble(config: Config, conversation: ConversationRef | None) -> str:
    prompt_parts = await public_build_memory_prompt_parts(
        "What should I remember?",
        "general",
        config,
        runtime_paths_for(config),
        current_execution_identity(),
        conversation=conversation,
    )
    return prompt_parts.session_preamble


def _memory_file(storage_path: Path, text: str) -> Path:
    workspace = agent_workspace_root_path(storage_path, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    memory_path = workspace / "MEMORY.md"
    memory_path.write_text(text, encoding="utf-8")
    return memory_path


_ENTRIES = "# Memory\n- [id=m1] Fact one.\n- [id=m2] Fact two.\n- [id=m3] Fact three.\n"
# The characters of the first three lines of _ENTRIES, each with its newline.
_THREE_ENTRY_LINES = len("# Memory\n- [id=m1] Fact one.\n- [id=m2] Fact two.\n")


@pytest.mark.asyncio
async def test_file_backend_conversation_keeps_its_entrypoint_after_lines_are_inserted(
    storage_path: Path,
    config: Config,
) -> None:
    """Curating MEMORY.md inserts lines at its top or mid-file, which must leave an uncapped copy as sent."""
    memory_path = _memory_file(storage_path, _ENTRIES)
    thread = ConversationRef((None, None), storage_path / "snapshots" / "thread.json")
    first = await _conversation_preamble(config, thread)

    memory_path.write_text(
        _ENTRIES.replace("# Memory\n", "# Memory\nNewest note.\n").replace("Fact two.\n", "Fact two.\nMid note.\n"),
        encoding="utf-8",
    )
    assert await _conversation_preamble(config, thread) == first
    assert "Mid note." in await _conversation_preamble(config, None)

    # Deleting a line the copy shows loads the file again.
    memory_path.write_text(memory_path.read_text(encoding="utf-8").replace("- [id=m3] Fact three.\n", ""), "utf-8")
    assert "Fact three." not in await _conversation_preamble(config, thread)


@pytest.mark.asyncio
async def test_file_backend_capped_conversation_keeps_its_entrypoint_after_memories_are_added(
    storage_path: Path,
    config: Config,
) -> None:
    """Lines appended past the cut leave the preamble byte-identical, kept copy or not; an edited kept line does not."""
    config.defaults.max_preload_file_chars = _THREE_ENTRY_LINES
    memory_path = _memory_file(storage_path, _ENTRIES)
    thread = ConversationRef((None, None), storage_path / "snapshots" / "thread.json")
    first = await _conversation_preamble(config, thread)
    first_fresh = await _conversation_preamble(config, None)
    assert _cut_marker(memory_path, _THREE_ENTRY_LINES) in first

    await add_agent_memory("Added fact.", "general", config)
    await add_agent_memory("Another added fact.", "general", config)
    assert await _conversation_preamble(config, thread) == first
    assert await _conversation_preamble(config, None) == first_fresh
    assert "Added fact." not in first_fresh

    memory_path.write_text(memory_path.read_text(encoding="utf-8").replace("Fact two.", "Fact 2."), "utf-8")
    edited = await _conversation_preamble(config, thread)
    assert "Fact 2." in edited
    assert "Fact two." not in edited


@pytest.mark.asyncio
async def test_file_backend_capped_conversation_reloads_its_entrypoint_after_a_line_is_inserted(
    storage_path: Path,
    config: Config,
) -> None:
    """A capped copy keeps only lines added at its end, so a line inserted inside its head loads it again."""
    config.defaults.max_preload_file_chars = _THREE_ENTRY_LINES
    memory_path = _memory_file(storage_path, _ENTRIES)
    thread = ConversationRef((None, None), storage_path / "snapshots" / "thread.json")
    assert "prompt limit" in await _conversation_preamble(config, thread)

    memory_path.write_text(_ENTRIES.replace("Fact one.\n", "Fact one.\nInserted.\n"), encoding="utf-8")
    assert "Inserted." in await _conversation_preamble(config, thread)


@pytest.mark.asyncio
async def test_file_backend_conversation_reloads_its_entrypoint_when_its_framing_prompts_change(
    storage_path: Path,
    config: Config,
) -> None:
    """A header or kept-copy notice override that only adds a line must reach the conversation."""
    memory_path = _memory_file(storage_path, _ENTRIES)
    thread = ConversationRef((None, None), storage_path / "snapshots" / "thread.json")
    await _conversation_preamble(config, thread)

    for name in ("FILE_MEMORY_ENTRYPOINT_HEADER_TEMPLATE", "FILE_MEMORY_ENTRYPOINT_KEPT_COPY_NOTICE"):
        memory_path.write_text(f"# Memory\nNote above {name}.\n" + _ENTRIES.removeprefix("# Memory\n"), "utf-8")
        config.prompts[name] = f"{PROMPT_DEFAULTS[name]}\nAdded to {name}."
        assert f"Added to {name}." in await _conversation_preamble(config, thread)


@pytest.mark.asyncio
async def test_file_backend_conversation_reloads_its_entrypoint_when_its_limit_or_marker_changes(
    storage_path: Path,
    config: Config,
) -> None:
    """A new limit or marker override that keeps the same lines still changes the marker the copy shows."""
    config.defaults.max_preload_file_chars = _THREE_ENTRY_LINES
    memory_path = _memory_file(storage_path, _ENTRIES)
    thread = ConversationRef((None, None), storage_path / "snapshots" / "thread.json")
    await _conversation_preamble(config, thread)

    config.defaults.max_preload_file_chars = _THREE_ENTRY_LINES + 1
    assert _cut_marker(memory_path, _THREE_ENTRY_LINES + 1) in await _conversation_preamble(config, thread)
    config.prompts["PRELOAD_FILE_CUT_MARKER_TEMPLATE"] = "Cut `{path}` at {max_chars}."
    assert f"Cut `{memory_path}` at {_THREE_ENTRY_LINES + 1}." in await _conversation_preamble(config, thread)


@pytest.mark.asyncio
async def test_file_backend_cut_conversation_reloads_its_entrypoint_once_the_file_fits(
    storage_path: Path,
    config: Config,
) -> None:
    """A copy that was cut drops its condense marker once the file fits, though the kept lines are unchanged."""
    config.defaults.max_preload_file_chars = _THREE_ENTRY_LINES
    memory_path = _memory_file(storage_path, _ENTRIES)
    thread = ConversationRef((None, None), storage_path / "snapshots" / "thread.json")
    assert "prompt limit" in await _conversation_preamble(config, thread)

    memory_path.write_text(_ENTRIES.replace("- [id=m3] Fact three.\n", ""), encoding="utf-8")
    fitted = await _conversation_preamble(config, thread)
    assert "Fact two." in fitted
    assert "prompt limit" not in fitted


@pytest.mark.asyncio
async def test_file_backend_conversation_reloads_its_entrypoint_when_a_line_break_changes(
    storage_path: Path,
    config: Config,
) -> None:
    """Only a line feed ends a line, so turning a carriage return into one is an edit, not an inserted line."""
    memory_path = _memory_file(storage_path, "# Memory\nx\ra\n")
    thread = ConversationRef((None, None), storage_path / "snapshots" / "thread.json")
    await _conversation_preamble(config, thread)

    memory_path.write_text("# Memory\nx\na\n", encoding="utf-8")
    assert (await _conversation_preamble(config, thread)).endswith("\nx\na")


@pytest.mark.asyncio
async def test_file_backend_conversation_clears_its_entrypoint_once_memory_is_emptied(
    storage_path: Path,
    config: Config,
) -> None:
    """A copy kept from a cut file keeps its marker, which an emptied file must clear."""
    config.defaults.max_preload_file_chars = 5
    memory_path = _memory_file(storage_path, "A fact longer than the limit.\n")
    thread = ConversationRef((None, None), storage_path / "snapshots" / "thread.json")
    assert "prompt limit" in await _conversation_preamble(config, thread)

    memory_path.write_text("", encoding="utf-8")
    assert await _conversation_preamble(config, thread) == ""


@pytest.mark.asyncio
async def test_file_backend_conversation_keeps_its_entrypoint_whose_first_line_is_indented(
    storage_path: Path,
    config: Config,
) -> None:
    """The preload trims the file's first line, which must not read as an edit once a line is inserted above it."""
    memory_path = _memory_file(storage_path, "  - [id=m1] Indented fact.\nSecond fact.\n")
    thread = ConversationRef((None, None), storage_path / "snapshots" / "thread.json")
    first = await _conversation_preamble(config, thread)
    assert "\n- [id=m1] Indented fact." in first

    memory_path.write_text("Newest note.\n" + memory_path.read_text(encoding="utf-8"), encoding="utf-8")
    assert await _conversation_preamble(config, thread) == first


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("préfère café", {"L'utilisateur préfère le café noir"}),
        ("Москве", {"Пользователь живёт в Москве"}),
        ("東京", {"ユーザーは東京に住んでいる"}),
        ("dark mode", {"User prefers dark mode"}),
        ("cafe\u0301", {"L'utilisateur préfère le café noir"}),
        ("thé", {"Le the\u0301 vert"}),
        ("हिन्दी", {"हिन्दी में नोट"}),
        ("عَرَبِيّ", {"نَصّ عَرَبِيّ"}),
        ("Pythonについて", {"Python runner_2"}),
        ("東京runner_2", {"ユーザーは東京に住んでいる", "Python runner_2"}),
        ("runner_2東京", {"ユーザーは東京に住んでいる", "Python runner_2"}),
        ("☕\ufe0frunner_2", {"Python runner_2"}),
    ],
)
async def test_file_backend_keyword_search_matches_non_ascii_words(
    config: Config,
    query: str,
    expected: set[str],
) -> None:
    """Keyword search splits the query into whole Unicode words, so accented and non-Latin words find their memory."""
    for content in (
        "User prefers dark mode",
        "L'utilisateur préfère le café noir",
        "Пользователь живёт в Москве",
        "ユーザーは東京に住んでいる",
        "Cafeteria runner",
        "Le the\u0301 vert",
        "हिन्दी में नोट",
        "نَصّ عَرَبِيّ",
        "Python runner_2",
    ):
        await add_agent_memory(content, "general", config)

    assert {result["memory"] for result in await search_agent_memories(query, "general", config)} == expected


@pytest.mark.asyncio
async def test_file_backend_search_skips_structured_line_duplicates(storage_path: Path, config: Config) -> None:

    await add_agent_memory("Project owner is Bas", "general", config)
    memories = await list_all_agent_memories("general", config)
    memory_id = memories[0]["id"]

    daily_file = agent_workspace_root_path(storage_path, "general") / "memory" / "2026-02-28.md"
    daily_file.parent.mkdir(parents=True, exist_ok=True)
    daily_file.write_text(f"- [id={memory_id}] Project owner is Bas\nProject owner is Bas\n", encoding="utf-8")

    results = await search_agent_memories("owner bas", "general", config, limit=10)
    matching_results = [result for result in results if result.get("memory") == "Project owner is Bas"]
    assert len(matching_results) == 1


@pytest.mark.asyncio
async def test_file_backend_memory_crud_and_scope(config: Config) -> None:

    await add_agent_memory("Original memory", "general", config)
    listed = await list_all_agent_memories("general", config)
    memory_id = listed[0]["id"]

    result = await get_agent_memory(memory_id, "general", config)
    assert result is not None
    assert result["memory"] == "Original memory"

    await update_agent_memory(memory_id, "Updated memory", "general", config)
    updated = await get_agent_memory(memory_id, "general", config)
    assert updated is not None
    assert updated["memory"] == "Updated memory"

    await delete_agent_memory(memory_id, "general", config)
    assert await get_agent_memory(memory_id, "general", config) is None

    await add_agent_memory("Private memory", "general", config)
    private_id = (await list_all_agent_memories("general", config))[0]["id"]
    assert await get_agent_memory(private_id, "calculator", config) is None
    with pytest.raises(ValueError, match=f"No memory found with id={private_id}"):
        await update_agent_memory(private_id, "Tampered", "calculator", config)


@pytest.mark.asyncio
@pytest.mark.parametrize("daily", [False, True], ids=["entrypoint", "daily"])
@pytest.mark.parametrize("action", ["update", "delete"])
async def test_file_backend_keeps_acknowledged_append_during_edit(
    action: Literal["update", "delete"],
    daily: bool,
    storage_path: Path,
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An edit of one snapshot must not replace away another caller's appended fact."""
    config.memory.search.mode = "keyword"
    runtime_paths = runtime_paths_for(config)
    editor = MemoryTools("general", config, runtime_paths)
    writer = MemoryTools("general", config, runtime_paths)
    workspace = agent_workspace_root_path(storage_path, "general")
    target = workspace / ("memory/2026-06-13.md" if daily else "MEMORY.md")
    target.parent.mkdir(parents=True)
    target.write_text(
        "Old note.\nKeep this note.\n" if daily else "# Memory\n\n- [id=m_old] Old note.\n",
        encoding="utf-8",
    )
    memory_id = "file:memory/2026-06-13.md:1" if daily else "m_old"

    rewrite_ready = threading.Event()
    resume_rewrite = threading.Event()
    append_started = threading.Event()
    append_line = file_backend_module._append_scope_markdown_line

    def pause_publish(directory_fd: int, filename: str, payload: bytes, *, file_mode: int | None) -> None:
        rewrite_ready.set()
        assert resume_rewrite.wait(10), "test did not release the edit"
        atomic_write_bytes_at(directory_fd, filename, payload, file_mode=file_mode)

    def observe_append(scope_path: Path, relative_path: Path, line: str, *, initial_text: bytes) -> None:
        if scope_path == workspace:
            append_started.set()
        append_line(scope_path, relative_path, line, initial_text=initial_text)

    async def append_fact() -> str:
        if daily:
            result = await asyncio.to_thread(append_agent_daily_memory, "New fact.", "general", config)
            assert result["metadata"]["source_file"] == target.relative_to(workspace).as_posix()
            return result["memory"]
        return await writer.memory("add", content="New fact.")

    monkeypatch.setattr(file_backend_module, "atomic_write_bytes_at", pause_publish)
    monkeypatch.setattr(file_backend_module, "_append_scope_markdown_line", observe_append)
    with patch.object(file_backend_module, "datetime") as clock:
        clock.now.return_value = datetime(2026, 6, 13, 12, tzinfo=UTC)
        async with asyncio.TaskGroup() as tasks:
            edit = tasks.create_task(
                editor.memory(action, memory_id=memory_id, content="Corrected note." if action == "update" else None),
            )
            try:
                assert await asyncio.to_thread(rewrite_ready.wait, 5), "edit did not reach publication"
                append = tasks.create_task(append_fact())
                assert await asyncio.to_thread(append_started.wait, 5), "append did not reach the writer"
                assert (
                    await asyncio.wait_for(
                        MemoryTools("calculator", config, runtime_paths).memory("add", content="Independent fact."),
                        5,
                    )
                    == "Memorized: Independent fact."
                )
                # An unlocked append can acknowledge while the stale replacement is paused.
                await asyncio.wait({append}, timeout=0.5)
            finally:
                resume_rewrite.set()

    assert edit.result() == (
        f"Updated memory [id={memory_id}]: Corrected note."
        if action == "update"
        else f"Deleted memory [id={memory_id}]"
    )
    assert append.result() == ("New fact." if daily else "Memorized: New fact.")
    reopened = MemoryTools("general", config, runtime_paths)
    assert "New fact." in await reopened.memory("list"), "an acknowledged append disappeared"
    if action == "update":
        assert await reopened.memory("get", memory_id=memory_id) == f"[id={memory_id}] Corrected note."
    else:
        assert await reopened.memory("get", memory_id=memory_id) == f"No memory found with id={memory_id}"


@pytest.mark.asyncio
async def test_file_backend_can_update_and_delete_unstructured_file_memory_line(
    storage_path: Path,
    config: Config,
) -> None:

    workspace = agent_workspace_root_path(storage_path, "general")
    daily_file = workspace / "memory" / "2026-06-13.md"
    daily_file.parent.mkdir(parents=True, exist_ok=True)
    daily_file.write_text("Old raw note.\nKeep this line.\n", encoding="utf-8")

    memory_id = "file:memory/2026-06-13.md:1"
    await update_agent_memory(memory_id, "Updated raw note.", "general", config)

    assert daily_file.read_text(encoding="utf-8") == "Updated raw note.\nKeep this line.\n"
    updated = await get_agent_memory(memory_id, "general", config)
    assert updated is not None
    assert updated["memory"] == "Updated raw note."

    await delete_agent_memory(memory_id, "general", config)
    assert daily_file.read_text(encoding="utf-8") == "\nKeep this line.\n"
    assert await get_agent_memory(memory_id, "general", config) is None


@pytest.mark.asyncio
async def test_file_backend_whitespace_only_update_deletes_unstructured_file_memory_line(
    storage_path: Path,
    config: Config,
) -> None:

    workspace = agent_workspace_root_path(storage_path, "general")
    daily_file = workspace / "memory" / "2026-06-13.md"
    daily_file.parent.mkdir(parents=True, exist_ok=True)
    daily_file.write_text("  Old raw note.\nKeep this line.\n", encoding="utf-8")

    memory_id = "file:memory/2026-06-13.md:1"
    await update_agent_memory(memory_id, "   \t", "general", config)

    assert daily_file.read_text(encoding="utf-8") == "\nKeep this line.\n"
    assert await get_agent_memory(memory_id, "general", config) is None


@pytest.mark.asyncio
async def test_file_backend_rejects_path_ids_outside_memory_files(
    storage_path: Path,
    config: Config,
) -> None:

    workspace = agent_workspace_root_path(storage_path, "general")
    docs_file = workspace / "docs" / "runbook.md"
    docs_file.parent.mkdir(parents=True, exist_ok=True)
    docs_file.write_text("Runbook instruction.\n", encoding="utf-8")
    soul_file = workspace / "SOUL.md"
    soul_file.write_text("Protected instruction.\n", encoding="utf-8")

    assert await get_agent_memory("file:docs/runbook.md:1", "general", config) is None
    assert await get_agent_memory("file:SOUL.md:1", "general", config) is None

    with pytest.raises(ValueError, match=r"No memory found with id=file:docs/runbook\.md:1"):
        await update_agent_memory("file:docs/runbook.md:1", "Changed.", "general", config)
    with pytest.raises(ValueError, match=r"No memory found with id=file:SOUL\.md:1"):
        await delete_agent_memory("file:SOUL.md:1", "general", config)

    assert docs_file.read_text(encoding="utf-8") == "Runbook instruction.\n"
    assert soul_file.read_text(encoding="utf-8") == "Protected instruction.\n"


@pytest.mark.asyncio
async def test_file_backend_rejects_unstructured_entrypoint_path_ids(
    storage_path: Path,
    config: Config,
) -> None:

    workspace = agent_workspace_root_path(storage_path, "general")
    memory_file = workspace / "MEMORY.md"
    memory_file.parent.mkdir(parents=True, exist_ok=True)
    memory_file.write_text(
        "# Memory\n\nCurated raw entrypoint line.\n- [id=m_existing] Structured entrypoint note.\n",
        encoding="utf-8",
    )
    original_content = memory_file.read_text(encoding="utf-8")

    structured = await get_agent_memory("m_existing", "general", config)
    assert structured is not None
    assert structured["memory"] == "Structured entrypoint note."
    assert await get_agent_memory("file:MEMORY.md:3", "general", config) is None

    with pytest.raises(ValueError, match=r"No memory found with id=file:MEMORY\.md:3"):
        await update_agent_memory("file:MEMORY.md:3", "Changed.", "general", config)
    with pytest.raises(ValueError, match=r"No memory found with id=file:MEMORY\.md:3"):
        await delete_agent_memory("file:MEMORY.md:3", "general", config)

    assert memory_file.read_text(encoding="utf-8") == original_content


@pytest.mark.asyncio
async def test_file_backend_ignores_empty_conversation(config: Config) -> None:
    """A direct provider call with no messages stores nothing."""
    await FileMemoryBackend().store_conversation(memory_context(config, "general", "store_conversation"), [])
    assert await list_all_agent_memories("general", config) == []


@pytest.mark.asyncio
async def test_file_backend_store_conversation_memory_uses_agent_scope_only(
    config: Config,
) -> None:

    await store_conversation_memory(
        "Remember this requirement",
        "general",
        "session123",
        config,
    )

    agent_results = await search_agent_memories("requirement", "general", config, limit=5)
    assert any("Remember this requirement" in result.get("memory", "") for result in agent_results)


@pytest.mark.asyncio
async def test_file_backend_team_scopes_do_not_collide(storage_path: Path, config: Config) -> None:

    await store_conversation_memory("Team one memory", ["a_b", "c"], "session-one", config)
    await store_conversation_memory("Team two memory", ["a", "b_c"], "session-two", config)

    team_one = _team_memory_file(storage_path, "team_a_b+c").read_text(encoding="utf-8")
    team_two = _team_memory_file(storage_path, "team_a+b_c").read_text(encoding="utf-8")
    assert "Team one memory" in team_one
    assert "Team two memory" not in team_one
    assert "Team two memory" in team_two
    assert "Team one memory" not in team_two


@pytest.mark.asyncio
async def test_worker_scoped_team_file_memory_can_be_read_updated_and_deleted(
    storage_path: Path,
    config: Config,
) -> None:
    """An edit through one member changes only that team record, and every other member sees it."""
    config.agents["general"].worker_scope = "user_agent"
    config.agents["calculator"].worker_scope = "user_agent"
    config.teams = {"gc": MockTeamConfig(agents=["general", "calculator"])}
    team_file = _team_memory_file(storage_path, "team_calculator+general")

    execution_identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="!room:example.org:$thread",
    )

    with detached_tool_scope(execution_identity):
        await store_conversation_memory("Team shared note", ["general", "calculator"], "session-alice", config)
        await store_conversation_memory("Unrelated deploy fact", ["general", "calculator"], "session-alice", config)

        general_results = await search_agent_memories("shared note", "general", config, limit=10)
        calculator_results = await search_agent_memories("shared note", "calculator", config, limit=10)
        assert len(general_results) == 1
        memory_id = general_results[0]["id"]
        assert [result["id"] for result in calculator_results] == [memory_id]

        loaded = await get_agent_memory(memory_id, "calculator", config)
        assert loaded is not None
        assert loaded["memory"] == "Team shared note"

        await update_agent_memory(memory_id, "Updated team shared note", "general", config)
        updated = await get_agent_memory(memory_id, "calculator", config)
        assert updated is not None
        assert updated["memory"] == "Updated team shared note"
        calculator_updated = await search_agent_memories("updated team", "calculator", config, limit=10)
        assert [result["memory"] for result in calculator_updated] == ["Updated team shared note"]
        assert "Unrelated deploy fact" in team_file.read_text(encoding="utf-8")

        await delete_agent_memory(memory_id, "calculator", config)
        assert await get_agent_memory(memory_id, "general", config) is None
        assert await search_agent_memories("updated team", "general", config, limit=10) == []

    team_text = team_file.read_text(encoding="utf-8")
    assert "Team shared note" not in team_text
    assert "Unrelated deploy fact" in team_text


@pytest.mark.asyncio
async def test_file_backend_rejects_path_traversal_memory_id(storage_path: Path, config: Config) -> None:

    await add_agent_memory("Safe memory", "general", config)
    secret_file = storage_path / "secret.md"
    secret_file.write_text("Do not read", encoding="utf-8")

    assert await get_agent_memory("file:../../secret.md:1", "general", config) is None


@pytest.mark.asyncio
async def test_worker_scoped_file_memory_uses_canonical_agent_workspace(
    storage_path: Path,
    config: Config,
) -> None:
    config.agents["general"].worker_scope = "user"

    canonical_workspace = agent_workspace_root_path(storage_path, "general")
    canonical_workspace.mkdir(parents=True, exist_ok=True)
    (canonical_workspace / "MEMORY.md").write_text("# Memory\n\nExisting worker memory.\n", encoding="utf-8")

    alice_identity = _identity("alice")

    with detached_tool_scope(alice_identity):
        await add_agent_memory("New worker memory", "general", config)
        prompt_parts = await build_memory_prompt_parts("worker memory", "general", config)

    content = (canonical_workspace / "MEMORY.md").read_text(encoding="utf-8")

    assert "Existing worker memory." in content
    assert "New worker memory" in content
    assert "Existing worker memory." in prompt_parts.session_preamble


@pytest.mark.asyncio
async def test_workspace_entrypoint_loaded_in_prompt(storage_path: Path, config: Config) -> None:
    workspace = agent_workspace_root_path(storage_path, "general")
    workspace.mkdir(parents=True)
    (workspace / "MEMORY.md").write_text("# Memory\n\nI prefer Python over JavaScript.\n", encoding="utf-8")

    prompt_parts = await build_memory_prompt_parts("What language?", "general", config)
    assert "I prefer Python over JavaScript." in prompt_parts.session_preamble
    assert (workspace / "MEMORY.md").read_text(encoding="utf-8").startswith("# Memory")


@pytest.mark.asyncio
async def test_workspace_daily_files_live_in_canonical_scope(storage_path: Path, config: Config) -> None:
    workspace = agent_workspace_root_path(storage_path, "general")
    workspace.mkdir(parents=True)

    result = append_agent_daily_memory("Daily note", "general", config)
    assert result["memory"] == "Daily note"

    daily_files = list((workspace / "memory").rglob("*.md"))
    assert len(daily_files) == 1
    assert "Daily note" in daily_files[0].read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("agent_timezone", "expected_date"),
    [("Europe/Amsterdam", "2026-03-21"), (None, "2026-03-20")],
)
def test_daily_file_date_follows_the_agent_timezone(
    storage_path: Path,
    config: Config,
    agent_timezone: str | None,
    expected_date: str,
) -> None:
    """The daily file is named by the agent's own date, or by the global timezone's date when it has none."""
    workspace = agent_workspace_root_path(storage_path, "general")
    workspace.mkdir(parents=True)
    config.timezone = "America/Los_Angeles"
    config.agents["general"].timezone = agent_timezone
    instant = datetime(2026, 3, 20, 23, 30, tzinfo=UTC)

    with patch("mindroom.memory.file_backend.datetime") as mock_datetime:
        mock_datetime.now.side_effect = instant.astimezone
        append_agent_daily_memory("Daily note", "general", config)

    assert [path.name for path in (workspace / "memory").rglob("*.md")] == [f"{expected_date}.md"]


@pytest.mark.asyncio
async def test_file_backend_ignores_symlinked_memory_entries(
    storage_path: Path,
    config: Config,
) -> None:
    """Links planted in the tool workspace must never be read by the primary process."""
    outside_dir = storage_path / "outside"
    outside_dir.mkdir()
    secret = outside_dir / "environ.md"
    secret.write_text("ANTHROPIC_API_KEY=super-secret-value\n", encoding="utf-8")

    workspace = agent_workspace_root_path(storage_path, "general")
    (workspace / "memory").mkdir(parents=True, exist_ok=True)
    (workspace / "MEMORY.md").symlink_to(secret)
    (workspace / "memory" / "planted.md").symlink_to(secret)
    (workspace / "memory" / "linked").symlink_to(outside_dir, target_is_directory=True)

    prompt_parts = await build_memory_prompt_parts("api key", "general", config)
    assert "super-secret-value" not in prompt_parts.session_preamble
    assert "super-secret-value" not in prompt_parts.transient_turn_context
    assert await list_all_agent_memories("general", config) == []
    assert await search_agent_memories("secret", "general", config, limit=5) == []
    assert await get_agent_memory("file:memory/planted.md:1", "general", config) is None
    assert await get_agent_memory("file:memory/linked/environ.md:1", "general", config) is None


@pytest.mark.asyncio
async def test_file_backend_add_refuses_to_write_through_a_symlinked_entrypoint(
    storage_path: Path,
    config: Config,
) -> None:
    """A planted link must not redirect a memory write outside the scope."""
    target = storage_path / "outside.md"
    target.write_text("Untouched target.\n", encoding="utf-8")

    workspace = agent_workspace_root_path(storage_path, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "MEMORY.md").symlink_to(target)

    with pytest.raises(OSError, match="Too many levels of symbolic links"):
        await add_agent_memory("Fresh memory entry", "general", config)

    assert target.read_text(encoding="utf-8") == "Untouched target.\n"


@pytest.mark.asyncio
# A regression blocks forever on the FIFO, so the run is aborted instead of hanging.
@pytest.mark.timeout(10, method="thread")
async def test_file_backend_skips_non_regular_memory_entries(storage_path: Path, config: Config) -> None:
    """A FIFO entrypoint must not block the per-turn prompt build."""
    workspace = agent_workspace_root_path(storage_path, "general")
    (workspace / "memory").mkdir(parents=True, exist_ok=True)
    os.mkfifo(workspace / "MEMORY.md")
    os.mkfifo(workspace / "memory" / "blocking.md")

    prompt_parts = await build_memory_prompt_parts("anything", "general", config)

    assert "[File memory:" not in prompt_parts.session_preamble
    assert await list_all_agent_memories("general", config) == []


@pytest.mark.asyncio
async def test_file_backend_caps_oversized_memory_files(storage_path: Path, config: Config) -> None:
    """An oversized memory file is read up to its cap instead of unbounded."""
    workspace = agent_workspace_root_path(storage_path, "general")
    daily_file = workspace / "memory" / "big.md"
    daily_file.parent.mkdir(parents=True, exist_ok=True)
    filler_line = "Filler note about deployment runbooks.\n"
    daily_file.write_text(
        filler_line * (1 + (1 << 20) // len(filler_line)) + "Sentinel note beyond the cap.\n",
        encoding="utf-8",
    )

    results = await list_all_agent_memories("general", config)

    assert [result["memory"] for result in results] == ["Filler note about deployment runbooks."]
    assert await search_agent_memories("sentinel", "general", config, limit=5) == []


@pytest.mark.asyncio
async def test_file_backend_lists_nested_memory_files_and_skips_bad_siblings(
    storage_path: Path,
    config: Config,
) -> None:
    """The no-follow walk finds nested notes while a planted sibling is skipped."""
    outside = storage_path / "outside.md"
    outside.write_text("Outside secret note.\n", encoding="utf-8")

    workspace = agent_workspace_root_path(storage_path, "general")
    nested = workspace / "memory" / "projects" / "api.md"
    nested.parent.mkdir(parents=True, exist_ok=True)
    nested.write_text("Nested project note.\n", encoding="utf-8")
    (workspace / "memory" / "daily.md").write_text("Daily note.\n", encoding="utf-8")
    (workspace / "memory" / "planted.md").symlink_to(outside)

    results = await list_all_agent_memories("general", config)

    assert [(result["id"], result["memory"]) for result in results] == [
        ("file:memory/daily.md:1", "Daily note."),
        ("file:memory/projects/api.md:1", "Nested project note."),
    ]
    nested_memory = await get_agent_memory("file:memory/projects/api.md:1", "general", config)
    assert nested_memory is not None
    assert nested_memory["memory"] == "Nested project note."


@pytest.mark.asyncio
async def test_file_backend_limits_memory_directory_depth(storage_path: Path, config: Config) -> None:

    workspace = agent_workspace_root_path(storage_path, "general")
    directory = workspace / "memory"
    for level in range(1, 10):
        directory /= f"level{level}"
        directory.mkdir(parents=True)
        (directory / "note.md").write_text(f"Note at level {level}.\n", encoding="utf-8")

    results = await list_all_agent_memories("general", config)

    assert sorted(result["memory"] for result in results) == sorted(f"Note at level {level}." for level in range(1, 9))


@pytest.mark.asyncio
async def test_file_backend_append_writes_header_and_separator(storage_path: Path, config: Config) -> None:

    workspace = agent_workspace_root_path(storage_path, "general")
    entrypoint = workspace / "MEMORY.md"

    await add_agent_memory("First fact", "general", config)
    first_id = (await list_all_agent_memories("general", config))[0]["id"]
    assert entrypoint.read_text(encoding="utf-8") == f"# Memory\n\n- [id={first_id}] First fact\n"

    entrypoint.write_text("# Memory\n\nCurated line without newline", encoding="utf-8")
    await add_agent_memory("Second fact", "general", config)
    second_id = (await list_all_agent_memories("general", config))[0]["id"]
    assert entrypoint.read_text(encoding="utf-8") == (
        f"# Memory\n\nCurated line without newline\n- [id={second_id}] Second fact\n"
    )


@pytest.mark.asyncio
async def test_file_backend_concurrent_first_appends_share_one_header(
    storage_path: Path,
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config.memory.search.mode = "keyword"
    payload_ready = threading.Event()
    resume_append = threading.Event()
    build_payload = file_backend_module._appended_payload

    def pause_first_payload(descriptor: int, file_stat: os.stat_result, line: str, *, initial_text: bytes) -> bytes:
        payload = build_payload(descriptor, file_stat, line, initial_text=initial_text)
        if line.endswith("First fact."):
            payload_ready.set()
            assert resume_append.wait(10), "test did not release the first append"
        return payload

    monkeypatch.setattr(file_backend_module, "_appended_payload", pause_first_payload)
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(add_agent_memory("First fact.", "general", config))
        try:
            assert await asyncio.to_thread(payload_ready.wait, 5)
            second = tasks.create_task(add_agent_memory("Second fact.", "general", config))
            await asyncio.wait({second}, timeout=0.5)
        finally:
            resume_append.set()

    entrypoint = agent_workspace_root_path(storage_path, "general") / "MEMORY.md"
    assert entrypoint.read_text(encoding="utf-8").count("# Memory\n") == 1
    assert {item["memory"] for item in await list_all_agent_memories("general", config)} == {
        "First fact.",
        "Second fact.",
    }


@pytest.mark.asyncio
async def test_file_backend_rewrite_keeps_file_permissions(storage_path: Path, config: Config) -> None:

    workspace = agent_workspace_root_path(storage_path, "general")
    daily_file = workspace / "memory" / "2026-06-13.md"
    daily_file.parent.mkdir(parents=True, exist_ok=True)
    daily_file.write_text("Old raw note.\n", encoding="utf-8")
    daily_file.chmod(0o640)

    await update_agent_memory("file:memory/2026-06-13.md:1", "New raw note.", "general", config)

    assert daily_file.read_text(encoding="utf-8") == "New raw note.\n"
    assert daily_file.stat().st_mode & 0o777 == 0o640


@pytest.mark.asyncio
async def test_file_backend_refuses_to_rewrite_undecodable_memory_file(storage_path: Path, config: Config) -> None:
    """A lossy decode must fail loudly instead of writing replacement characters back."""
    workspace = agent_workspace_root_path(storage_path, "general")
    daily_file = workspace / "memory" / "2026-06-13.md"
    daily_file.parent.mkdir(parents=True, exist_ok=True)
    original = b"Caf\xe9 note.\n- [id=m_latin] Structured caf\xe9 note.\n"
    daily_file.write_bytes(original)

    listed = await list_all_agent_memories("general", config)
    assert {result["id"] for result in listed} == {"m_latin", "file:memory/2026-06-13.md:1"}

    with pytest.raises(ValueError, match="not valid UTF-8"):
        await update_agent_memory("m_latin", "Changed.", "general", config)
    with pytest.raises(ValueError, match="not valid UTF-8"):
        await delete_agent_memory("file:memory/2026-06-13.md:1", "general", config)

    assert daily_file.read_bytes() == original


def test_semantic_memory_scores_keep_the_hybrid_rank_order() -> None:
    """A keyword-lifted hit keeps its rank: each score is the best cosine similarity at or below it."""
    hits = [
        SearchHit(content="keyword match", meta_data={"source_path": "a.md", DISTANCE_KEY: 0.7}),
        SearchHit(content="close vector", meta_data={"source_path": "b.md", DISTANCE_KEY: 0.2}),
        SearchHit(content="far vector", meta_data={"source_path": "c.md", DISTANCE_KEY: 0.5}),
    ]

    results = semantic_file_search._memory_results_from_hits(hits, scope_user_id="agent")

    assert [result["memory"] for result in results] == ["keyword match", "close vector", "far vector"]
    assert [result["score"] for result in results] == pytest.approx([0.8, 0.8, 0.5])


@pytest.mark.asyncio
async def test_only_edits_of_the_agents_own_memory_refresh_its_semantic_index(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Semantic search indexes the agent's own scope, so editing a team memory schedules no re-index."""
    config.memory.search.mode = "semantic"
    config.teams = {"pair": MockTeamConfig(agents=["general", "calculator"])}
    refreshed: list[str] = []
    monkeypatch.setattr(
        "mindroom.memory.file_backend.schedule_semantic_file_memory_refresh",
        lambda **kwargs: refreshed.append(str(kwargs["scope_user_id"])),
    )
    await store_conversation_memory("Quarterly metrics reviewed", ["general", "calculator"], "session", config)
    await add_agent_memory("Quarterly notes kept", "general", config)
    refreshed.clear()
    # An editable search matches by keyword, so it finds both memories before the semantic index is built.
    outcome = await public_search_agent_memories(
        "Quarterly",
        "general",
        config,
        runtime_paths_for(config),
        limit=5,
        editable=True,
    )
    entries = {entry["memory"]: entry["id"] for entry in outcome.results}

    await update_agent_memory(
        entries["Quarterly metrics reviewed"],
        "Quarterly metrics reviewed twice",
        "general",
        config,
    )
    assert refreshed == []
    await update_agent_memory(entries["Quarterly notes kept"], "Quarterly notes kept twice", "general", config)
    assert refreshed == ["agent_general"]


@pytest.mark.asyncio
async def test_agent_and_team_matches_rank_together_within_the_limit(config: Config) -> None:
    """A full team match outranks the agent's partial matches, and the limit cuts across both scopes."""
    config.teams = {"pair": MockTeamConfig(agents=["general", "calculator"])}
    await add_agent_memory("Quarterly notes kept", "general", config)
    await add_agent_memory("Budget notes kept", "general", config)
    await store_conversation_memory("Quarterly budget approved", ["general", "calculator"], "session", config)

    results = await search_agent_memories("quarterly budget", "general", config, 2)

    assert [(result["memory"], result["user_id"]) for result in results] == [
        ("Quarterly budget approved", "team_calculator+general"),
        ("Quarterly notes kept", "agent_general"),
    ]


@pytest.mark.asyncio
async def test_file_backend_refuses_an_agent_without_file_memory(config: Config) -> None:
    """Only an agent on file memory gets a file-memory root, the one this backend reads and writes."""
    config.agents["general"].memory_backend = "mem0"
    backend = FileMemoryBackend()

    with pytest.raises(ValueError, match="did not resolve a file-memory root"):
        await backend.list_all(memory_context(config, "general", "list_all"), limit=5)
