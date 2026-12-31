"""Mem0 memory on a real local Chroma store, with offline embeddings and memory-model replies."""

from __future__ import annotations

import asyncio
import json
import math
import threading
from typing import TYPE_CHECKING
from unittest.mock import patch

import httpx
import pytest
from anthropic import AuthenticationError
from anthropic.types import Message as AnthropicMessage
from chromadb.api.rust import RustBindingsAPI
from mem0.embeddings.base import EmbeddingBase
from mem0.memory.storage import SQLiteManager
from mem0.utils.factory import EmbedderFactory
from mem0.vector_stores.chroma import ChromaDB
from ollama import Client as OllamaClient

from mindroom.config.agent import AgentConfig, AgentPrivateConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.memory import MemoryConfig, _MemoryEmbedderConfig, _MemoryLLMConfig
from mindroom.config.models import EmbedderConfig
from mindroom.constants import resolve_runtime_paths, tracking_dir
from mindroom.custom_tools.memory import MemoryTools
from mindroom.file_locks import file_lock_is_held
from mindroom.memory.config import _OwnedMem0Store, create_memory_instance, drain_retired_mem0_stores, mem0_chroma_path
from mindroom.memory.functions import (
    add_agent_memory,
    build_memory_prompt_parts,
    delete_agent_memory,
    list_all_agent_memories,
    search_agent_memories,
    store_conversation_memory,
    update_agent_memory,
)
from mindroom.orchestrator import main
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from mem0 import AsyncMemory
    from mem0.configs.embeddings.base import BaseEmbedderConfig

    from mindroom.constants import RuntimePaths
    from mindroom.embeddings.base import EmbeddingPurpose


def _unit(cosine: float, axis: int = 1) -> list[float]:
    """Return a unit vector with ``cosine`` similarity to the query vector, leaning towards ``axis``."""
    vector = [cosine, 0.0, 0.0, 0.0]
    vector[axis] = math.sqrt(1 - cosine**2)
    return vector


# The query embeds as [1, 0, 0, 0]. Chroma measures squared L2 distance, which is 2 - 2 * cosine for unit vectors.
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

    def embed(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
        del purpose
        return [list(_VECTORS.get(text, _OTHER_TEXT_VECTOR)) for text in texts]

    async def aembed(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
        return self.embed(texts, purpose=purpose)


class _TableLocalEmbedding(EmbeddingBase):
    """Replace Mem0's huggingface embedder, which both local providers load, with the table vectors, offline."""

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        del memory_action
        return list(_VECTORS.get(text, _OTHER_TEXT_VECTOR))


def _claude_reply(*, facts: list[str], thinking_first: bool) -> AnthropicMessage:
    """Return a Claude message carrying Mem0's extraction JSON, after a thinking block as thinking models reply."""
    text_block = {"type": "text", "text": json.dumps({"memory": [{"text": fact} for fact in facts]})}
    thinking_block = {"type": "thinking", "thinking": "Listing the facts worth keeping.", "signature": "sig"}
    return AnthropicMessage.model_validate(
        {
            "id": "msg_extraction",
            "type": "message",
            "role": "assistant",
            "content": [thinking_block, text_block] if thinking_first else [text_block],
            "model": "claude-sonnet-5-6",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 50, "output_tokens": 20},
        },
    )


class _FakeAnthropicClient:
    """Answer every Messages API request with one canned reply, or raise it when it is an error."""

    def __init__(self, reply: AnthropicMessage | Exception, prompts: list[str], api_key: str | None) -> None:
        self.messages = self
        self.api_key = api_key
        self._custom_headers: dict[str, str] = {}
        self._reply = reply
        self._prompts = prompts

    def create(self, **request: object) -> AnthropicMessage:
        self._prompts.append(json.dumps(request["messages"]))
        if isinstance(self._reply, Exception):
            raise self._reply
        return self._reply


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """Return a config whose Mem0 memory embeds through OpenAI and extracts with Claude."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MATRIX_HOMESERVER": "http://localhost:8008", "MINDROOM_NAMESPACE": ""},
    )
    memory = MemoryConfig(
        backend="mem0",
        embedder=_MemoryEmbedderConfig(
            provider="openai",
            config=EmbedderConfig(model="text-embedding-3-small", api_key="sk-test"),
        ),
        llm=_MemoryLLMConfig(provider="anthropic", config={"model": "claude-sonnet-5-6", "api_key": "sk-ant-test"}),
    )
    agents = {
        "general": AgentConfig(display_name="General", role="General assistant"),
        "calculator": AgentConfig(display_name="Calculator", role="Calculator assistant"),
        "mind": AgentConfig(display_name="Mind", role="Personal assistant", private=AgentPrivateConfig(per="user")),
    }
    teams = {"pair": TeamConfig(display_name="Pair", role="Pair of agents", agents=["general", "calculator"])}
    return bind_runtime_paths(Config(agents=agents, teams=teams, memory=memory), runtime_paths)


@pytest.fixture
def claude_reply() -> list[AnthropicMessage | Exception]:
    """Hold the reply the memory model gives; a test replaces it before writing."""
    return [_claude_reply(facts=[], thinking_first=False)]


@pytest.fixture
def extraction_prompts() -> list[str]:
    """Collect the messages of every request the memory model receives."""
    return []


@pytest.fixture(autouse=True)
def offline_mem0(claude_reply: list[AnthropicMessage | Exception], extraction_prompts: list[str]) -> Iterator[None]:
    """Run real Mem0 and Chroma with table embeddings and a canned Claude reply."""
    with (
        patch("mindroom.embeddings.factory.create_configured_embedder", return_value=_TableEmbedder()),
        patch(
            "anthropic.Anthropic",
            side_effect=lambda **kwargs: _FakeAnthropicClient(
                claude_reply[0],
                extraction_prompts,
                kwargs.get("api_key"),
            ),
        ),
    ):
        yield


async def _remember(
    config: Config,
    claude_reply: list[AnthropicMessage | Exception],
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
async def test_memory_search_ranks_the_closest_memory_first_and_drops_cosine_below_one_tenth(
    config: Config,
    claude_reply: list[AnthropicMessage | Exception],
) -> None:
    """Mem0 reports Chroma hits as 1 / (1 + distance); search keeps their order and the cosine-0.1 cutoff."""
    await _remember(config, claude_reply, ["PR review", "Hardware notes", "Barely related", "Hardly related"])
    await _remember(config, claude_reply, ["Grocery list", "Opposite of everything"])

    results = await _search(config)

    assert [memory for memory, _ in results] == ["PR review", "Hardware notes", "Barely related"]
    assert [score for _, score in results] == pytest.approx([1.0, 1 / 1.4, 1 / 2.7])


@pytest.mark.asyncio
async def test_an_exact_team_memory_outranks_the_agents_loosely_related_memories(
    config: Config,
    claude_reply: list[AnthropicMessage | Exception],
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
    recall = await _search(config, limit=3)
    # A larger limit leaves room, so the unrelated agent memories must stay out by the cutoff alone.
    search = await _search(config, limit=5)

    assert [memory for memory, _ in recall] == [_TEAM_MEMORY, "Recipe one", "Recipe two"]
    assert [score for _, score in recall] == pytest.approx([1.0, 1 / 1.8, 1 / 2.0])
    assert [memory for memory, _ in search] == [_TEAM_MEMORY, "Recipe one", "Recipe two", "Recipe three"]


@pytest.mark.asyncio
async def test_conversation_memory_closes_chroma_before_recording_usage(config: Config) -> None:
    """A blocked usage write cannot keep the conversation's Mem0 store open."""
    stops_at_recording: list[int] = []

    async def record_usage(*_args: object, **_kwargs: object) -> None:
        stops_at_recording.append(stop_store.call_count)

    with (
        patch.object(RustBindingsAPI, "stop", autospec=True, side_effect=RustBindingsAPI.stop) as stop_store,
        patch("mindroom.memory._mem0_backend.record_helper_usage", side_effect=record_usage),
    ):
        await store_conversation_memory(
            "The meeting is Friday.",
            "general",
            "session-alice",
            config,
            runtime_paths_for(config),
        )

    assert stops_at_recording == [1]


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
    claude_reply: list[AnthropicMessage | Exception],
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
    claude_reply: list[AnthropicMessage | Exception],
) -> None:
    """A Claude extraction reply that opens with a thinking block still stores the facts in its text block."""
    facts = ["PR review", "Hardware notes", "Grocery list"]
    await _remember(config, claude_reply, facts, thinking_first=True)
    runtime_paths = runtime_paths_for(config)

    stored = await list_all_agent_memories("general", config, runtime_paths)

    assert sorted(memory["memory"] for memory in stored) == sorted(facts)


@pytest.mark.asyncio
async def test_a_failed_memory_model_call_reaches_the_memory_tool_without_the_rejected_key(
    config: Config,
    claude_reply: list[AnthropicMessage | Exception],
) -> None:
    """Mem0 raises the provider's error text when extraction fails, and the tool output redacts its credentials."""
    rejected_key = "sk-ant-" + "api03-" + "Zq9Xw8Vu7Ts6Rq5Po4Nm3Lk2Ji1Hg0Fe9Dc8Ba7"
    message = f"Error code: 401 - invalid x-api-key {rejected_key}"
    response = httpx.Response(401, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    claude_reply[0] = AuthenticationError(message, response=response, body=None)
    runtime_paths = runtime_paths_for(config)
    tools = MemoryTools("general", config, runtime_paths)

    result = await tools.memory(action="add", content="Remember my notes.")

    assert result.startswith("Failed to store memory: LLM extraction failed: Error code: 401 - invalid x-api-key ")
    assert rejected_key not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["model", "store"])
async def test_a_save_and_a_search_that_first_open_one_store_together_both_succeed(
    config: Config,
    claude_reply: list[AnthropicMessage | Exception],
    phase: str,
) -> None:
    """After a restart, the last turn's memory save and the next message's search can first open one store together."""
    config.memory.embedder.provider = "sentence_transformers"
    first_start = threading.Event()
    finish_first_start = threading.Event()
    start_store = RustBindingsAPI.start
    init_embedder = _TableLocalEmbedding.__init__

    def block_first_start() -> None:
        if not first_start.is_set():
            first_start.set()
            assert finish_first_start.wait(5)
        assert finish_first_start.is_set(), f"Overlapping {phase} construction"

    def slow_model_load(embedder: _TableLocalEmbedding, settings: BaseEmbedderConfig) -> None:
        if phase == "model":
            block_first_start()
        init_embedder(embedder, settings)

    def slow_first_start(api: RustBindingsAPI) -> None:
        # Chroma has registered the store's client but has not started it yet.
        if phase == "store":
            block_first_start()
        start_store(api)

    with (
        patch.dict(EmbedderFactory.provider_to_class, {"huggingface": f"{__name__}.{_TableLocalEmbedding.__name__}"}),
        patch("mindroom.memory.config.ensure_sentence_transformers_dependencies"),
        patch.object(_TableLocalEmbedding, "__init__", slow_model_load),
        patch.object(RustBindingsAPI, "start", slow_first_start),
    ):
        saving = asyncio.create_task(_remember(config, claude_reply, ["PR review"]))
        try:
            assert await asyncio.to_thread(first_start.wait, 5)
            searching = asyncio.create_task(_search(config))
            # An overlapping build reaches the blocked constructor during this wait.
            await asyncio.wait({searching}, timeout=0.5)
        finally:
            finish_first_start.set()
        await asyncio.gather(saving, searching)

        assert [memory for memory, _ in await _search(config)] == ["PR review"]


async def _cancel_blocked(task: asyncio.Task[object], blocked: threading.Event) -> None:
    assert await asyncio.to_thread(blocked.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(asyncio.shield(task), timeout=1)


@pytest.mark.asyncio
async def test_cancelled_mem0_provider_construction_does_not_hold_storage(config: Config) -> None:
    """The DB drain can finish before Ollama answers, and the retired build never opens a database."""
    config.memory.embedder = _MemoryEmbedderConfig(provider="ollama", config=EmbedderConfig(model="nomic-embed-text"))
    paths = runtime_paths_for(config)
    root = paths.storage_root / "memory"
    listing = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    build = _OwnedMem0Store.build

    def list_models(_client: OllamaClient) -> dict:
        listing.set()
        assert release.wait(5)
        return {"models": [{"model": "nomic-embed-text:latest"}]}

    def finish_build(store: _OwnedMem0Store, settings: dict, paths: RuntimePaths, *, needs_llm: bool) -> AsyncMemory:
        try:
            return build(store, settings, paths, needs_llm=needs_llm)
        finally:
            finished.set()

    async def open_memory() -> None:
        async with create_memory_instance(root, config, paths, needs_llm=False):
            pytest.fail("The cancelled build yielded memory")

    with patch.object(OllamaClient, "list", list_models), patch.object(_OwnedMem0Store, "build", finish_build):
        opening = asyncio.create_task(open_memory())
        try:
            await _cancel_blocked(opening, listing)
            draining = asyncio.create_task(drain_retired_mem0_stores(paths.storage_root))
            _, pending = await asyncio.wait({draining}, timeout=1)
            assert not pending, "The retired store drain is waiting for Ollama"
            await draining
        finally:
            release.set()
            await asyncio.gather(opening, return_exceptions=True)
            assert await asyncio.to_thread(finished.wait, 5)
            await drain_retired_mem0_stores(paths.storage_root)

    assert not (mem0_chroma_path(root) / "chroma.sqlite3").exists()
    assert not (root / "mem0" / "history.db").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["construction", "search", "entity"])
async def test_cancelled_mem0_recall_releases_the_response_before_chroma(config: Config, phase: str) -> None:
    """A cancelled response can unwind while its Mem0 worker still owns the last Chroma client."""
    blocked = threading.Event()
    release = threading.Event()
    stopped = threading.Event()
    start = RustBindingsAPI.start
    stop = RustBindingsAPI.stop
    search = ChromaDB.search

    def wait_for_release() -> None:
        blocked.set()
        assert release.wait(5)

    def start_store(api: RustBindingsAPI) -> None:
        start(api)
        if phase == "construction":
            wait_for_release()

    def stop_store(api: RustBindingsAPI) -> None:
        stop(api)
        stopped.set()

    def search_store(store: ChromaDB, *args: object, **kwargs: object) -> object:
        kind = "entity" if store.collection_name.endswith("_entities") else "search"
        if phase == kind:
            wait_for_release()
        return search(store, *args, **kwargs)

    with (
        patch.object(RustBindingsAPI, "start", start_store),
        patch.object(RustBindingsAPI, "stop", autospec=True, side_effect=stop_store) as stop_call,
        patch.object(ChromaDB, "search", search_store),
        patch("mem0.memory.main.extract_entities", return_value=[("thing", "PR review")]),
    ):
        recall = asyncio.create_task(build_memory_prompt_parts(_QUERY, "general", config, runtime_paths_for(config)))
        try:
            await _cancel_blocked(recall, blocked)
            stop_call.assert_not_called()
        finally:
            release.set()
            await asyncio.gather(recall, return_exceptions=True)
            assert await asyncio.to_thread(stopped.wait, 5)
        stop_call.assert_called_once()

    assert await _search(config) == []


@pytest.mark.asyncio
async def test_cancelled_memory_add_does_not_wait_for_extraction_or_save_its_result(
    config: Config,
    claude_reply: list[AnthropicMessage | Exception],
) -> None:
    """A stopped memory tool leaves its running SDK request alone, but does not persist the returned facts."""
    claude_reply[0] = _claude_reply(facts=["PR review"], thinking_first=False)
    extracting = threading.Event()
    release = threading.Event()
    returned = threading.Event()
    create = _FakeAnthropicClient.create

    def extract(client: _FakeAnthropicClient, **request: object) -> AnthropicMessage:
        extracting.set()
        try:
            assert release.wait(5)
            return create(client, **request)
        finally:
            returned.set()

    tools = MemoryTools("general", config, runtime_paths_for(config))
    with (
        patch.object(_FakeAnthropicClient, "create", extract),
        patch.object(ChromaDB, "insert", autospec=True, side_effect=ChromaDB.insert) as insert,
        patch.object(SQLiteManager, "save_messages", autospec=True, side_effect=SQLiteManager.save_messages) as save,
    ):
        adding = asyncio.create_task(tools.memory(action="add", content="Remember my notes."))
        try:
            await _cancel_blocked(adding, extracting)
        finally:
            release.set()
            await asyncio.gather(adding, return_exceptions=True)
            assert await asyncio.to_thread(returned.wait, 5)
        insert.assert_not_called()
        save.assert_not_called()
    assert await _search(config) == []


@pytest.mark.asyncio
async def test_runtime_keeps_storage_until_a_cancelled_mem0_write_closes(config: Config) -> None:
    """The reply unwinds promptly but shutdown cannot release storage during an admitted SQLite write."""
    paths = runtime_paths_for(config)
    lock_path = tracking_dir(paths) / "runtime.lock"
    tearing_down = asyncio.Event()
    writing = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    save_messages = SQLiteManager.save_messages
    close = SQLiteManager.close

    def save(manager: SQLiteManager, *args: object, **kwargs: object) -> None:
        writing.set()
        assert release.wait(5)
        save_messages(manager, *args, **kwargs)

    def close_history(manager: SQLiteManager) -> None:
        had_connection = manager.connection is not None
        close(manager)
        if had_connection:
            closed.set()

    async def run_runtime(*_args: object, **_kwargs: object) -> None:
        adding = asyncio.create_task(add_agent_memory("A note.", "general", config, paths))
        await _cancel_blocked(adding, writing)

    async def close_tool_logs(_root: Path) -> None:
        tearing_down.set()

    with (
        patch.object(SQLiteManager, "save_messages", save),
        patch.object(SQLiteManager, "close", close_history),
        patch("mindroom.orchestrator._run_runtime", side_effect=run_runtime),
        patch("mindroom.orchestrator.aclose_tool_call_logs", side_effect=close_tool_logs),
    ):
        runtime = asyncio.create_task(main(log_level="INFO", runtime_paths=paths, api=False))
        try:
            await asyncio.wait_for(tearing_down.wait(), timeout=5)
            assert not closed.is_set()
            assert file_lock_is_held(lock_path)
        finally:
            release.set()
            await runtime
            assert await asyncio.to_thread(closed.wait, 5)
    assert not file_lock_is_held(lock_path)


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
    extraction_prompts: list[str],
) -> None:
    """Each private instance keeps Mem0's recent-message context beside its own memories, not in one shared file."""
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

    alice_extraction, bob_extraction = extraction_prompts
    assert "4512" in alice_extraction
    assert "Plan my week." in bob_extraction
    assert "4512" not in bob_extraction
    assert set(runtime_paths.storage_root.rglob("history.db")) == {
        resolve_agent_storage("mind", config, runtime_paths, identity).state_root / "mem0" / "history.db"
        for identity in (alice, bob)
    }
