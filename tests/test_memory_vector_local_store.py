"""Vector memory on a real SQLite store, with offline embeddings and Messages API replies."""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import sys
import threading
from dataclasses import replace
from typing import TYPE_CHECKING

import httpx
import pytest
import pytest_asyncio

from mindroom.config.agent import AgentConfig, AgentPrivateConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.memory import MemoryConfig, _MemoryEmbedderConfig, _MemoryLLMConfig
from mindroom.config.models import EmbedderConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools.memory import MemoryTools
from mindroom.embeddings.errors import EmbedderRequestError
from mindroom.memory import vector_store
from mindroom.memory.functions import (
    add_agent_memory,
    delete_agent_memory,
    list_all_agent_memories,
    search_agent_memories,
    store_conversation_memory,
    update_agent_memory,
)
from mindroom.orchestration.storage_preparation import prepare_configured_storage
from mindroom.providers.anthropic import messages as anthropic_adapter
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.memory_test_support import pause_insert_facts
from tests.providers.anthropic_family_support import claude_message
from tests.providers.golden_support import Wire, claude_stream_events, sse_response
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from mindroom.embeddings.base import EmbeddingPurpose


def _unit(cosine: float, axis: int = 1) -> list[float]:
    """Return a unit vector with ``cosine`` similarity to the query vector, leaning towards ``axis``."""
    vector = [cosine, 0.0, 0.0, 0.0]
    vector[axis] = math.sqrt(1 - cosine**2)
    return vector


# The query embeds as [1, 0, 0, 0]. The store measures squared L2 distance, which is 2 - 2 * cosine for unit vectors.
_QUERY = "PR review"
_VECTORS = {
    "PR review": _unit(1.0),
    "Hardware notes": _unit(0.8),
    "Barely related": _unit(0.15),
    "Hardly related": _unit(0.05),
    "Grocery list": _unit(0.0),
    # Not unit length: squared L2 distance 16 from the query.
    "Opposite of everything": [-3.0, 0.0, 0.0, 0.0],
}
# The agent's own memories: three loosely related ones, enough to fill a three-memory recall, and two unrelated ones.
_AGENT_MEMORY_COSINES = {
    "Recipe one": 0.6,
    "Recipe two": 0.5,
    "Recipe three": 0.4,
    "Recipe four": 0.0,
    "Recipe five": 0.0,
}
for _axis, (_text, _cosine) in enumerate(_AGENT_MEMORY_COSINES.items()):
    _VECTORS[_text] = _unit(_cosine, axis=1 + _axis % 3)
_TEAM_MEMORY = "Team PR review checklist"
_VECTORS[_TEAM_MEMORY] = _unit(1.0)
_OTHER_TEXT_VECTOR = _unit(0.0, axis=2)


class _TableEmbedder:
    """Embed each known text as its table vector, offline."""

    sends_batches = True

    def __init__(self) -> None:
        self.calls: list[tuple[EmbeddingPurpose, list[str]]] = []

    async def aembed(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
        self.calls.append((purpose, list(texts)))
        return [list(_VECTORS.get(text, _OTHER_TEXT_VECTOR)) for text in texts]


def _claude_reply(*, facts: list[str], thinking_first: bool) -> httpx.Response:
    text_block = {"type": "text", "text": json.dumps({"memory": [{"text": fact} for fact in facts]})}
    thinking_block = {"type": "thinking", "thinking": "Listing the facts worth keeping.", "signature": "sig"}
    blocks = [thinking_block, text_block] if thinking_first else [text_block]
    message = claude_message(blocks, usage={"input_tokens": 50, "output_tokens": 20})
    return sse_response(claude_stream_events(message), named=True)


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """Return a config whose vector memory embeds through OpenAI and extracts with Claude."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MATRIX_HOMESERVER": "http://localhost:8008", "MINDROOM_NAMESPACE": ""},
    )
    memory = MemoryConfig(
        backend="vector",
        embedder=_MemoryEmbedderConfig(
            provider="openai",
            config=EmbedderConfig(model="text-embedding-3-small", api_key="sk-test"),
        ),
        llm=_MemoryLLMConfig(
            provider="anthropic",
            config={
                "model": "claude-sonnet-5-6",
                "api_key": "sk-ant-test",
                "anthropic_base_url": "https://claude.example.test",
                "temperature": 0.5,
            },
        ),
    )
    agents = {
        "general": AgentConfig(display_name="General", role="General assistant"),
        "calculator": AgentConfig(display_name="Calculator", role="Calculator assistant"),
        "mind": AgentConfig(display_name="Mind", role="Personal assistant", private=AgentPrivateConfig(per="user")),
    }
    teams = {"pair": TeamConfig(display_name="Pair", role="Pair of agents", agents=["general", "calculator"])}
    return bind_runtime_paths(Config(agents=agents, teams=teams, memory=memory), runtime_paths)


@pytest.fixture
def claude_reply() -> list[httpx.Response]:
    """Hold the reply the memory model gives; a test replaces it before writing."""
    return [_claude_reply(facts=[], thinking_first=False)]


@pytest.fixture
def embedder(monkeypatch: pytest.MonkeyPatch) -> _TableEmbedder:
    """Supply deterministic embeddings while the store ranks real vectors."""
    table = _TableEmbedder()
    monkeypatch.setattr("mindroom.memory.config.create_configured_embedder", lambda *_a, **_kw: table)
    return table


@pytest_asyncio.fixture(autouse=True)
async def extraction_wire(
    claude_reply: list[httpx.Response],
    embedder: _TableEmbedder,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[Wire]:
    """Run the real Messages API adapter against canned SSE, leaving the store and helper unchanged."""
    del embedder
    wire = Wire(lambda _request: claude_reply.pop(0) if len(claude_reply) > 1 else claude_reply[0])
    build = anthropic_adapter.build_provider
    monkeypatch.setattr(
        anthropic_adapter,
        "build_provider",
        lambda *args, **kwargs: replace(build(*args, **kwargs), http_client=wire.client),
    )
    async with wire.client:
        yield wire


async def _remember(
    config: Config,
    claude_reply: list[httpx.Response],
    facts: list[str],
    *,
    thinking_first: bool = False,
) -> None:
    claude_reply[0] = _claude_reply(facts=facts, thinking_first=thinking_first)
    runtime_paths = runtime_paths_for(config)
    added = await add_agent_memory("Remember my notes.", "general", config, runtime_paths)
    assert added is not None
    assert added.status == "created"


async def _search(config: Config, *, limit: int = 5) -> list[tuple[str, float]]:
    runtime_paths = runtime_paths_for(config)
    outcome = await search_agent_memories(
        _QUERY,
        "general",
        config,
        runtime_paths,
        limit=limit,
    )
    assert outcome.degraded_reason is None
    return [(result["memory"], result["score"]) for result in outcome.results]


@pytest.mark.asyncio
async def test_memory_search_ranks_raw_l2_and_drops_distant_results(
    config: Config,
    claude_reply: list[httpx.Response],
) -> None:
    """Search scores match released Chroma, with the cutoff applied to squared L2, not cosine."""
    await _remember(config, claude_reply, ["PR review", "Hardware notes", "Barely related", "Hardly related"])
    await _remember(config, claude_reply, ["Grocery list", "Opposite of everything"])

    results = await _search(config)

    assert [memory for memory, _ in results] == ["PR review", "Hardware notes", "Barely related"]
    assert [score for _, score in results] == pytest.approx([1.0, 1 / 1.4, 1 / 2.7])


@pytest.mark.asyncio
async def test_an_exact_team_memory_outranks_the_agents_loosely_related_memories(
    config: Config,
    claude_reply: list[httpx.Response],
    embedder: _TableEmbedder,
) -> None:
    """Agent and team hits are ranked together, so the agent's own memories cannot push out a better team match."""
    await _remember(config, claude_reply, list(_AGENT_MEMORY_COSINES))
    claude_reply[0] = _claude_reply(facts=[_TEAM_MEMORY], thinking_first=False)
    runtime_paths = runtime_paths_for(config)
    await store_conversation_memory(
        "Our checklist for PR review.",
        ["general", "calculator"],
        "session-pair",
        config,
        runtime_paths,
    )

    # Automatic recall searches with a limit of three, which the agent's own memories could fill.
    embedder.calls.clear()
    recall = await _search(config, limit=3)
    assert embedder.calls == [("query", [_QUERY])]
    # A larger limit leaves room, so the unrelated agent memories must stay out by the cutoff alone.
    search = await _search(config, limit=5)

    assert [memory for memory, _ in recall] == [_TEAM_MEMORY, "Recipe one", "Recipe two"]
    assert [score for _, score in recall] == pytest.approx([1.0, 1 / 1.8, 1 / 2.0])
    assert [memory for memory, _ in search] == [_TEAM_MEMORY, "Recipe one", "Recipe two", "Recipe three"]


async def _team_facts(config: Config, member: str) -> dict[str, str]:
    """Return the team facts ``member`` finds, by text, with their IDs; unknown texts all embed as one vector."""
    runtime_paths = runtime_paths_for(config)
    outcome = await search_agent_memories(
        "Team notes",
        member,
        config,
        runtime_paths,
        limit=20,
    )
    assert outcome.degraded_reason is None
    return {
        result["memory"]: result["id"] for result in outcome.results if result["user_id"] == "team_calculator+general"
    }


@pytest.mark.asyncio
async def test_editing_or_deleting_one_team_fact_through_a_member_changes_only_that_fact_for_every_member(
    config: Config,
    claude_reply: list[httpx.Response],
) -> None:
    """One team fact edited or deleted through one member leaves every other fact of its turn, for both members."""
    runtime_paths = runtime_paths_for(config)
    for prompt, facts in (
        ("Our team notes.", ["Team fact one", "Team fact two", "Team fact three"]),
        ("More team notes.", ["Team fact four", "Team fact five"]),
    ):
        claude_reply[0] = _claude_reply(facts=facts, thinking_first=False)
        await store_conversation_memory(
            prompt,
            ["general", "calculator"],
            "session-pair",
            config,
            runtime_paths,
        )
    seen_by_general = await _team_facts(config, "general")

    await delete_agent_memory(
        seen_by_general["Team fact one"],
        "general",
        config,
        runtime_paths,
    )
    await update_agent_memory(
        seen_by_general["Team fact four"],
        "Team fact four, revised",
        "general",
        config,
        runtime_paths,
    )

    expected = {"Team fact two", "Team fact three", "Team fact four, revised", "Team fact five"}
    assert set(await _team_facts(config, "general")) == expected
    assert set(await _team_facts(config, "calculator")) == expected


@pytest.mark.asyncio
async def test_claude_reply_that_starts_with_thinking_stores_its_extracted_memories(
    config: Config,
    claude_reply: list[httpx.Response],
    extraction_wire: Wire,
) -> None:
    """A Claude extraction reply that opens with a thinking block still stores the facts in its text block."""
    facts = ["PR review", "Hardware notes", "Grocery list"]
    await _remember(config, claude_reply, facts, thinking_first=True)
    runtime_paths = runtime_paths_for(config)

    stored = await list_all_agent_memories("general", config, runtime_paths)

    assert sorted(memory["memory"] for memory in stored) == sorted(facts)
    [request] = extraction_wire.requests
    assert str(request.url).startswith("https://claude.example.test/v1/messages")
    assert request.headers["X-Api-Key"] == "sk-ant-test"
    body = extraction_wire.body()
    assert not {"temperature", "top_p", "top_k"} & body.keys()
    assert body["max_tokens"] == 2000
    item = body["output_config"]["format"]["schema"]["$defs"]["_ExtractedFact"]
    assert set(item["properties"]) == {"text", "id", "attributed_to", "linked_memory_ids"}
    assert item["required"] == ["text"]


@pytest.mark.asyncio
async def test_claude_extraction_recovers_from_transient_failure(
    config: Config,
    claude_reply: list[httpx.Response],
    extraction_wire: Wire,
) -> None:
    """A transient Messages API rejection must not discard the fact or replay the whole add."""
    claude_reply[:] = [
        httpx.Response(503, headers={"Retry-After": "0.001"}),
        _claude_reply(facts=["Saved after recovery"], thinking_first=False),
    ]
    paths = runtime_paths_for(config)
    added = await add_agent_memory("Remember my notes.", "general", config, paths)
    assert added is not None
    assert added.status == "created"
    assert len(extraction_wire.requests) == 2
    assert extraction_wire.body(0) == extraction_wire.body(1)
    assert [row["memory"] for row in await list_all_agent_memories("general", config, paths)] == [
        "Saved after recovery",
    ]


@pytest.mark.asyncio
async def test_a_failed_memory_model_call_reaches_the_memory_tool_without_the_rejected_key(
    config: Config,
    claude_reply: list[httpx.Response],
    extraction_wire: Wire,
) -> None:
    """A genuine Messages API rejection must reach the tool without disclosing credentials."""
    rejected_key = "sk-ant-" + "api03-" + "Zq9Xw8Vu7Ts6Rq5Po4Nm3Lk2Ji1Hg0Fe9Dc8Ba7"
    claude_reply[0] = httpx.Response(
        401,
        json={
            "type": "error",
            "error": {
                "type": "authentication_error",
                "message": f"invalid x-api-key {rejected_key}",
            },
        },
    )
    runtime_paths = runtime_paths_for(config)
    tools = MemoryTools("general", config, runtime_paths)

    result = await tools.memory(action="add", content="Remember my notes.")

    assert result.startswith("Failed to store memory:")
    assert "invalid x-api-key" in result or "401" in result
    assert rejected_key not in result
    assert len(extraction_wire.requests) == 1


@pytest.mark.asyncio
async def test_search_racing_first_save_never_sees_partial_facts(
    config: Config,
    claude_reply: list[httpx.Response],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reader racing the first writer sees none of its uncommitted facts."""
    entered, commit = threading.Event(), threading.Event()
    pause_insert_facts(monkeypatch, entered, commit)
    saving = asyncio.create_task(_remember(config, claude_reply, ["PR review"]))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        assert await _search(config) == []
    finally:
        commit.set()
        await saving
    assert await _search(config) == [("PR review", 1.0)]


def test_team_collection_rejects_different_width_in_a_new_scope(tmp_path: Path) -> None:
    """A changed embedder endpoint cannot poison recall across teams sharing one collection."""
    path = vector_store.vector_memory_path(tmp_path)
    first, second = "team_calculator+general", "team_general+helper"
    original = vector_store.VectorStore(path, "active", (first,))
    empty = vector_store.VectorStore(path, "active", (second,))
    visible = vector_store.VectorStore(path, "active", (first, second))
    vector = vector_store.encode_vector([1, 0])
    wrong_width = vector_store.encode_vector([1, 0, 0])
    original.add({"Original fact": (vector, {})}, [])

    assert empty.search(wrong_width, 5) == []  # A read may not inspect the other team's records.
    with pytest.raises(EmbedderRequestError, match="dimensions do not match"):
        empty.add({"Incompatible fact": (wrong_width, {})}, [])

    assert empty.list_all(5) == []
    assert [row["memory"] for row in visible.search(vector, 5)] == ["Original fact"]


@pytest.mark.parametrize("operation", ["update", "delete"])
def test_direct_team_mutation_clears_only_the_affected_scope_and_collection(tmp_path: Path, operation: str) -> None:
    """A member may see several teams, but a direct change clears context only for the target record's team."""
    path = vector_store.vector_memory_path(tmp_path)
    first, second = "team_calculator+general", "team_general+helper"
    unrelated = vector_store.VectorStore(path, "active", (first,))
    target = vector_store.VectorStore(path, "active", (second,))
    inactive = vector_store.VectorStore(path, "inactive", (second,))
    visible = vector_store.VectorStore(path, "active", (first, second))
    vector = vector_store.encode_vector([1, 0])
    recent = [{"role": "user", "content": "Original facts"}]
    for store in (unrelated, target, inactive):
        store.add({"Original fact": (vector, {})}, recent)
    [fact] = target.list_all(5)
    if operation == "update":
        assert visible.update(fact["id"], "Corrected fact", vector)
    else:
        assert visible.delete(fact["id"])

    assert target.extraction_context(vector)[1] == []
    assert unrelated.extraction_context(vector)[1] == recent
    assert inactive.extraction_context(vector)[1] == recent


@pytest.mark.asyncio
async def test_first_recall_after_restart_rolls_back_a_hot_journal(
    config: Config,
    claude_reply: list[httpx.Response],
) -> None:
    """The converged boot skips the store, but first recall recovers the last committed facts."""
    paths = runtime_paths_for(config)
    await prepare_configured_storage(paths, config)
    await _remember(config, claude_reply, ["PR review"])
    root = resolve_agent_storage("general", config, paths, None).state_root
    database = vector_store.vector_memory_path(root)
    crash = """\
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute('PRAGMA cache_size = 1')
db.execute('BEGIN IMMEDIATE')
db.execute('UPDATE facts SET text = ?', ('uncommitted' * 20000,))
os._exit(0)
"""
    await asyncio.to_thread(subprocess.run, [sys.executable, "-c", crash, str(database)], check=True, timeout=10)
    journal = database.with_name(f"{database.name}-journal")
    assert journal.is_file()
    await prepare_configured_storage(paths, config)
    assert journal.is_file()

    assert await _search(config) == [("PR review", 1.0)]
    assert not journal.exists()


def _requester(requester_id: str) -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name="mind",
        requester_id=requester_id,
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=f"session-{requester_id}",
    )


@pytest.mark.asyncio
async def test_one_requesters_messages_never_reach_another_requesters_private_memory_extraction(
    config: Config,
    extraction_wire: Wire,
) -> None:
    """Each private instance keeps recent messages in its own primary state, even for a save with zero facts."""
    runtime_paths = runtime_paths_for(config)
    alice = _requester("@alice:example.org")
    bob = _requester("@bob:example.org")
    for identity, prompt in ((alice, "My locker code is 4512."), (bob, "Plan my week.")):
        await store_conversation_memory(
            prompt,
            "mind",
            identity.session_id,
            config,
            runtime_paths,
            execution_identity=identity,
        )

    alice_extraction, bob_extraction = [json.dumps(extraction_wire.body(i)["messages"]) for i in range(2)]
    assert "4512" in alice_extraction
    assert "Plan my week." in bob_extraction
    assert "4512" not in bob_extraction
    assert set(runtime_paths.storage_root.rglob("facts.sqlite3")) == {
        resolve_agent_storage("mind", config, runtime_paths, identity).state_root / "vector_memory" / "facts.sqlite3"
        for identity in (alice, bob)
    }


@pytest.mark.asyncio
async def test_identical_extraction_in_one_scope_reports_no_write(
    config: Config,
    claude_reply: list[httpx.Response],
) -> None:
    """An explicit add extracts several facts, but repeating them does not claim to store more."""
    facts = ["PR review", "Hardware notes"]
    await _remember(config, claude_reply, facts)
    paths = runtime_paths_for(config)
    outcome = await add_agent_memory("Repeat my notes.", "general", config, paths)
    assert outcome is not None
    assert outcome.status == "duplicate"
    assert sorted(item["memory"] for item in await list_all_agent_memories("general", config, paths)) == sorted(facts)
