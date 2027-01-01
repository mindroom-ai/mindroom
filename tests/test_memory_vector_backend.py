"""Policy, usage and cancellation through the built-in vector memory facade."""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import suppress
from datetime import date
from hashlib import sha256
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from mindroom.ai_policy import AIPolicyError
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.config.memory import _MemoryLLMConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools.memory import MemoryTools
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.embeddings.errors import EmbedderRequestError
from mindroom.embeddings.health_state import get_embedder_failure, reset_embedder_health_generation
from mindroom.helper_usage import HelperUsageOwner, helper_usage_owner_context
from mindroom.llm.provider import ModelIdentity
from mindroom.memory import vector_store
from mindroom.memory.functions import (
    add_agent_memory,
    build_memory_prompt_parts,
    delete_agent_memory,
    get_agent_memory,
    list_all_agent_memories,
    search_agent_memories,
    store_conversation_memory,
    update_agent_memory,
)
from mindroom.memory.shared import MemoryNotFoundError
from mindroom.redaction import REDACTED
from mindroom.reply_turn.locked_turn import LockedTurns
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system import dependencies
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.turn_origin import classify_turn_origin
from mindroom.usage.stats import collect_admin_usage
from mindroom.usage.storage import SYSTEM_USAGE_ENTITY
from tests.fakes.scripted_model import Await, ScriptedModel, answer, usage
from tests.history_helpers import _completed_run
from tests.memory_test_support import (
    TestMemoryEmbedder,
    extraction_new_messages,
    offline_vector_memory,
    pause_insert_facts,
    wire_openai_extraction,
)
from tests.providers.family_support import chat_chunk
from tests.providers.golden_support import Wire, sse_response
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for
from tests.support.turn_mocks import make_visible_message

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.embeddings.base import EmbeddingPurpose
    from mindroom.memory.shared import MemoryResult


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """Build a scoped vector-memory fixture with one team and an unrelated agent."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})
    agents = {name: AgentConfig(display_name=name) for name in ("one", "two", "three")}
    teams = {"pair": TeamConfig(display_name="Pair", role="Pair", agents=["one", "two"])}
    return bind_runtime_paths(Config(agents=agents, teams=teams), paths)


async def _agent_facts(config: Config, agent: str = "one") -> list[MemoryResult]:
    return await list_all_agent_memories(agent, config, runtime_paths_for(config))


@pytest.mark.asyncio
async def test_spoofed_metadata_cannot_retarget_add_or_authorize_crud(config: Config) -> None:
    """Identity derives from the facade, not content metadata or a caller's knowledge of a UUID."""
    paths = runtime_paths_for(config)
    async with offline_vector_memory():
        await add_agent_memory(
            "The launch is on Friday",
            "one",
            config,
            paths,
            metadata={"user_id": "agent_three", "agent": "three", "id": "chosen", "data": "wrong", "source": "tool"},
        )
        await store_conversation_memory("The launch is on Friday", ["one", "two"], "turn", config, paths)
        [own] = await _agent_facts(config)
        assert own["metadata"] == {"agent": "one", "source": "tool"}
        assert own["id"] != "chosen"
        results = (await search_agent_memories("launch", "one", config, paths)).results
        assert {row["user_id"] for row in results} == {"agent_one", "team_one+two"}
        assert len({row["id"] for row in results}) == 2
        assert results[0]["memory"] == results[1]["memory"]
        for row in results:
            assert await get_agent_memory(row["id"], "three", config, paths) is None
            with pytest.raises(MemoryNotFoundError):
                await delete_agent_memory(row["id"], "three", config, paths)
            with pytest.raises(MemoryNotFoundError):
                await update_agent_memory(row["id"], "planted edit", "three", config, paths)


@pytest.mark.asyncio
async def test_pre_add_denial_does_not_embed_but_direct_crud_does_not_extract(config: Config) -> None:
    """Deny before querying related facts and preserve separate policy for directly editing one ID."""
    paths = runtime_paths_for(config)
    embedder = TestMemoryEmbedder()
    async with offline_vector_memory(embedder=embedder) as model:
        await add_agent_memory("Old launch notes", "one", config, paths)
        [record] = await _agent_facts(config)
        config.ai_policy = AIPolicyConfig(default="any", purposes={"memory": []})
        embedder.calls.clear()
        result = await MemoryTools("one", config, paths).memory(action="add", content="New launch notes")
        assert "memory.llm is blocked for memory" in result
        assert not embedder.calls
        with pytest.raises(AIPolicyError, match=r"memory\.llm"):
            await add_agent_memory("More launch notes", "one", config, paths)
        await update_agent_memory(record["id"], "Corrected launch notes", "one", config, paths)
        assert (await _agent_facts(config))[0]["memory"] == "Corrected launch notes"
        assert embedder.calls == [("document", ["Corrected launch notes"])]
        assert len(model.requests) == 1
        config.ai_policy.purposes["embedding"] = []
        with pytest.raises(AIPolicyError, match=r"memory\.embedder"):
            await delete_agent_memory(record["id"], "one", config, paths)
        del config.ai_policy.purposes["embedding"]
        await delete_agent_memory(record["id"], "one", config, paths)
        assert await _agent_facts(config) == []
        assert embedder.calls == [("document", ["Corrected launch notes"])]


@pytest.mark.asyncio
async def test_no_fact_still_retains_recent_context_and_malformed_reply_does_not(config: Config) -> None:
    """Keep valid no-op context separate from new evidence and do not commit a malformed reply."""
    paths = runtime_paths_for(config)
    long_message = "é" * 301
    model = ScriptedModel(
        [
            answer('{"memory":[{"text":"Autre sujet"},{"text":"Lancement à Paris"}]}'),
            answer('{"memory":[]}'),
            answer('{"memory":[{"text":"Do not save me"},2]}'),
            answer('{"memory":[{"text":"Launch is Thursday"}]}'),
        ],
    )
    async with offline_vector_memory(model):
        await add_agent_memory("Project notes", "one", config, paths)
        assert await add_agent_memory(long_message, "one", config, paths) is None
        assert (
            extraction_new_messages(model.requests[-1].messages[-1].get_content_string()) == f"user: {long_message}\n"
        )
        with pytest.raises(ValueError, match="invalid or incomplete facts"):
            await add_agent_memory("Malformed extraction", "one", config, paths)
        assert {row["memory"] for row in await _agent_facts(config)} == {"Lancement à Paris", "Autre sujet"}
        await add_agent_memory("Lancement à Paris", "one", config, paths)
    prompt = model.requests[-1].messages[-1].get_content_string()
    today = date.fromisoformat(prompt.split("\n## Observation Date\n")[1].splitlines()[0]).isoformat()
    assert prompt == (
        "## Summary\n\n\n## Last k Messages\n"
        f"user: Project notes\nuser: {long_message[:300]}...\n\n\n"
        "## Recently Extracted Memories\n[]\n\n## Existing Memories\n"
        '[{"id": "0", "text": "Lancement à Paris"}, {"id": "1", "text": "Autre sujet"}]\n\n'
        f"## New Messages\nuser: Lancement à Paris\n\n\n## Observation Date\n{today}\n\n"
        f"## Current Date\n{today}\n\n# Output:"
    )
    assert {row["memory"] for row in await _agent_facts(config)} == {
        "Launch is Thursday",
        "Lancement à Paris",
        "Autre sujet",
    }


@pytest.mark.asyncio
async def test_extraction_attribution_is_per_record_and_does_not_grant_authority(config: Config) -> None:
    """Persist descriptive attribution without interpreting IDs or links as edits or scope claims."""
    paths = runtime_paths_for(config)
    model = ScriptedModel([answer('{"memory":[{"text":"Existing fact"}]}')])
    async with offline_vector_memory(model):
        await add_agent_memory("Original input", "one", config, paths)
        [original] = await _agent_facts(config)
        records = [
            {
                "text": "A user fact",
                "id": original["id"],
                "attributed_to": "user",
                "linked_memory_ids": [original["id"]],
            },
            {"text": "An assistant fact", "attributed_to": "assistant"},
            {"text": "No attribution", "id": 7, "linked_memory_ids": "not an array", "user_id": "agent_three"},
            {"text": "A user fact", "attributed_to": "assistant"},
        ]
        model.turns.append(answer(json.dumps({"memory": records})))
        await add_agent_memory("More input", "one", config, paths, metadata={"source": "tool"})
    facts = {row["memory"]: row for row in await _agent_facts(config)}
    assert facts.pop("Existing fact") == original
    assert {key: row["metadata"] for key, row in facts.items()} == {
        "A user fact": {"agent": "one", "source": "tool", "attributed_to": "user"},
        "An assistant fact": {"agent": "one", "source": "tool", "attributed_to": "assistant"},
        "No attribution": {"agent": "one", "source": "tool"},
    }
    assert len({original["id"], *(row["id"] for row in facts.values())}) == 4
    assert await _agent_facts(config, "three") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["update", "delete"])
async def test_direct_mutation_invalidates_recent_extraction_context(config: Config, operation: str) -> None:
    """An old manual input must not reach extraction for a subsequent, unrelated turn."""
    paths = runtime_paths_for(config)
    model = ScriptedModel([answer('{"memory":[{"text":"Launch is Friday"}]}'), answer('{"memory":[]}')])
    async with offline_vector_memory(model):
        await add_agent_memory("Remember the old Friday launch date.", "one", config, paths)
        [fact] = await _agent_facts(config)
        if operation == "update":
            await update_agent_memory(fact["id"], "Launch is Thursday", "one", config, paths)
        else:
            await delete_agent_memory(fact["id"], "one", config, paths)
        await store_conversation_memory("Prepare the checklist.", "one", "next-turn", config, paths)

    prompt = model.requests[-1].messages[-1].get_content_string()
    assert "## Last k Messages\n\n\n## Recently Extracted Memories" in prompt
    assert extraction_new_messages(prompt) == "user: Prepare the checklist.\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "ollama"])
async def test_completed_turn_extraction_receives_attributed_redacted_messages(config: Config, provider: str) -> None:
    """Use compact role lines for lookup and attributed, redacted data for extraction."""
    paths = runtime_paths_for(config)
    config.memory.embedder.provider = provider
    embedder = TestMemoryEmbedder()
    model = ScriptedModel([answer('{"memory":[]}')])
    previous = make_visible_message(sender="@first:test.local", body="password: sample-only-key", event_id="$prev")
    async with offline_vector_memory(model, embedder=embedder):
        await store_conversation_memory(
            "My project ships Friday.",
            "one",
            "turn",
            config,
            paths,
            [previous],
            "@second:test.local",
        )
    # The OpenAI embedder keeps its existing newline-to-space normalization.
    lookup = f"assistant: password: {REDACTED}\nuser: My project ships Friday.\n"
    assert embedder.calls == [("query", [lookup.replace("\n", " ") if provider == "openai" else lookup])]
    prompt = model.requests[-1].messages[-1].get_content_string()
    assert extraction_new_messages(prompt) == (
        f"assistant: @first:test.local: password: {REDACTED}\nuser: @second:test.local: My project ships Friday.\n"
    )


@pytest.mark.asyncio
async def test_completed_handoff_preserves_author_at_vector_extraction(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The native extraction request names the verified writer without changing the write scope."""
    paths = runtime_paths_for(config)
    config.memory.llm = _MemoryLLMConfig(provider="openai", config={"api_key": "test-key", "model": "gpt-6-luna"})
    locked = LockedTurns(MagicMock(runtime_paths=paths))
    locked.deps.runtime.config = config
    locked.deps.runtime.orchestrator.effective_policy_config.return_value = config
    requester = "@alice:example.org"
    author = "@planner:example.org"
    origin = classify_turn_origin(
        transport_sender_id=author,
        requester_id=requester,
        sender_entity_name="planner",
        requester_entity_name=None,
        source_kind=TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
        original_sender=requester,
        trusted_user_relay=True,
        handoff_author_id=author,
    )
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="one",
        requester_id=requester,
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-alice",
    )
    body = "Check the library hours."
    queue = locked.memory_persistence(
        agent_name="one",
        config=config,
        plugins=config_plugins(config, paths),
        turn_id="reply",
        memory_exposures=None,
        session_id="session-alice",
        execution_identity=identity,
        prompt=f"{body}\npassword: sample-only-key\n{'x' * 70_000}",
        thread_history=(),
        user_id=requester,
        hook_source=None,
        origin=origin,
    )
    assert queue is not None
    wire = Wire(
        sse_response(
            [
                chat_chunk({"content": '{"memory":[{"text":"Check the library hours."}]}'}),
                chat_chunk({}, finish_reason="stop"),
                chat_chunk(None),
                "[DONE]",
            ],
        ),
    )
    wire_openai_extraction(monkeypatch, wire)
    monkeypatch.setattr("mindroom.memory.config.create_configured_embedder", lambda *_a, **_kw: TestMemoryEmbedder())
    async with wire.client:
        queue()
        assert await wait_for_background_tasks(timeout=5, owner=locked.deps.runtime)

    assert len(wire.requests) == 1
    _, user = wire.body()["messages"]
    assert extraction_new_messages(user["content"]) == (
        f'user: <msg from="{author}" requester="{requester}"><![CDATA[{body}\npassword: {REDACTED}]]></msg>\n'
    )
    [fact] = await _agent_facts(config)
    assert (fact["user_id"], fact["memory"]) == ("agent_one", body)
    assert await _agent_facts(config, "three") == []


@pytest.mark.asyncio
async def test_missing_numpy_with_auto_install_disabled_degrades_without_model_requests(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A minimal install can still answer a reply when vector recall is unavailable."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MINDROOM_NO_AUTO_INSTALL_TOOLS": "1"},
    )
    installed = dependencies.check_deps_installed
    monkeypatch.setattr(dependencies, "check_deps_installed", lambda deps: deps != ["numpy"] and installed(deps))
    embedder = TestMemoryEmbedder()
    async with offline_vector_memory(embedder=embedder) as model:
        outcome = await search_agent_memories("A question", "one", config, paths)
        result = await MemoryTools("one", config, paths).memory(action="add", content="A fact")

    assert outcome.results == []
    assert outcome.degraded_reason == "vector memory requires NumPy; install the numpy extra"
    assert result == f"Failed to store memory: {outcome.degraded_reason}"
    assert not embedder.calls
    assert not model.requests
    assert not list(tmp_path.rglob("facts.sqlite3"))


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_kind", ["tool", "turn", "team", "system"])
@pytest.mark.parametrize("fails", [False, True], ids=["stored", "embedder-rejected"])
async def test_extraction_usage_is_once_even_after_paid_work_cannot_be_stored(
    config: Config,
    owner_kind: str,
    fails: bool,
) -> None:
    """Store usage for each real owner even if a spent completion cannot be embedded."""
    paths = runtime_paths_for(config)
    owner = HelperUsageOwner(
        storage_factory=lambda: create_session_storage("one", config, paths, execution_identity=None),
        session_id="session",
        initial_session=ConversationSession(kind="agent", session_id="session", owner_id="one"),
    )
    # Automatic turn usage is attached to a conversation that already exists, just like the normal handoff.
    if owner_kind == "turn":
        assert owner.initial_session is not None
        owner.storage_factory().save_replay_seed(owner.initial_session, [_completed_run("completed-turn")])

    class Embedder(TestMemoryEmbedder):
        async def aembed(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
            if fails and purpose == "document":
                msg = "embedder authentication failed (HTTP 401)"
                raise EmbedderRequestError(msg)
            return await super().aembed(texts, purpose=purpose)

    model = ScriptedModel(
        [answer('{"memory":[{"text":"One fact worth storing"}]}', usage(50, 20))],
        identity=ModelIdentity(id="gpt-6-luna", provider="OpenAI"),
    )
    async with offline_vector_memory(model, embedder=Embedder()):
        if owner_kind in {"turn", "team"}:
            caller = "one" if owner_kind == "turn" else ["one", "two"]
            await store_conversation_memory("New fact", caller, "session", config, paths, user_id="@human:test.local")
        elif owner_kind == "tool":
            with helper_usage_owner_context(owner):
                result = await MemoryTools("one", config, paths).memory(action="add", content="New fact")
            assert result.startswith("Failed to store memory" if fails else "Memorized")
        elif fails:
            with pytest.raises(EmbedderRequestError):
                await add_agent_memory("New fact", "one", config, paths)
        else:
            assert (await add_agent_memory("New fact", "one", config, paths)).status == "created"
    rows = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True).request_breakdown
    assert rows is not None
    [row] = [row for row in rows if row.kind == "memory_extraction"]
    assert (row.model_provider, row.model, row.totals.total_tokens) == ("OpenAI", "gpt-6-luna", 70)
    assert row.entity == ("one" if owner_kind in {"tool", "turn"} else SYSTEM_USAGE_ENTITY)
    assert len(await _agent_facts(config)) == int(not fails and owner_kind != "team")


@pytest.mark.asyncio
async def test_chat_extraction_sends_the_mem0_system_prompt(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """The actual JSON-mode request carries the bundled instructions byte-for-byte."""
    paths = runtime_paths_for(config)
    config.memory.llm = _MemoryLLMConfig(provider="openai", config={"api_key": "test-key", "model": "gpt-6-luna"})
    wire = Wire(
        sse_response(
            [
                chat_chunk({"content": '{"memory":[]}'}),
                chat_chunk({}, finish_reason="stop"),
                chat_chunk(None),
                "[DONE]",
            ],
        ),
    )
    wire_openai_extraction(monkeypatch, wire)
    monkeypatch.setattr("mindroom.memory.config.create_configured_embedder", lambda *_a, **_kw: TestMemoryEmbedder())
    async with wire.client:
        assert await add_agent_memory("A fact to consider", "one", config, paths) is None
    body = wire.body()
    assert body["response_format"] == {"type": "json_object"}
    system, user = body["messages"]
    assert system["role"] == "developer"  # OpenAI's wire role for the system message.
    assert sha256(system["content"].encode()).hexdigest() == (
        "ad19187a37813ef77ee156e714c0650e6ec749e0264bdc07d499bc9b24115155"
    )
    assert user["content"].endswith("# Output:")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "stop", "expected"),
    [
        pytest.param('```json\n{"memory":[{"text":"A fact"}]}\n```', "stop", "A fact", id="json-fence"),
        pytest.param('```\n{"memory":[{"text":"A fact"}]}\n```', "stop", "A fact", id="bare-fence"),
        pytest.param('plan it</think>{"memory":[{"text":"A fact"}]}', "stop", "A fact", id="implicit-thinking"),
        pytest.param(
            'plan it</think>```json\n{"memory":[{"text":"A fact"}]}\n```',
            "stop",
            "A fact",
            id="implicit-thinking-fence",
        ),
        pytest.param(
            '{"memory":[{"text":"Keep </think> literally"}]}',
            "stop",
            "Keep </think> literally",
            id="literal-think-tag",
        ),
        pytest.param(
            '```json\n{"memory":[{"text":"Keep </think> literally"}]}\n```',
            "stop",
            "Keep </think> literally",
            id="fenced-literal-think-tag",
        ),
        pytest.param('plan it</think>{"memory":[]} {"memory":[]}', "stop", None, id="thinking-mixed-objects"),
        pytest.param('{"memory":[{"text":"A fact"}],"error":"incomplete"}', "stop", None, id="extra-field"),
        pytest.param('{"memory":[{"text":"   "}]}', "stop", None, id="blank-text"),
        pytest.param('{"memory":[{"text":"  A fact  "}]}', "stop", "  A fact  ", id="preserve-whitespace"),
        pytest.param('{"memory":"incomplete"} {"memory":[{"text":"A fact"}]}', "stop", None, id="mixed-objects"),
        pytest.param('Here are the facts:\n```json\n{"memory":[{"text":"A fact"}]}\n```', "stop", None, id="prose"),
        pytest.param('```\n{"memory":[]}\n```\n```\n{"memory":[]}\n```', "stop", None, id="multiple-fences"),
        pytest.param('```json\n{"memory":[{"text":"A fact"}]}\n```', "length", None, id="truncated"),
        pytest.param('{"memory":[{"text":"A fact"},', "stop", None, id="partial-json"),
        pytest.param("", "length", None, id="empty-truncation"),
    ],
)
async def test_chat_extraction_only_accepts_one_strict_complete_object_and_records_usage(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    content: str,
    stop: str,
    expected: str | None,
) -> None:
    """Accept just the complete object with its optional fence, never repair or retry an invalid answer."""
    paths = runtime_paths_for(config)
    config.memory.llm = _MemoryLLMConfig(provider="openai", config={"api_key": "test-key", "model": "gpt-6-luna"})
    wire = Wire(
        sse_response(
            [chat_chunk({"content": content}), chat_chunk({}, finish_reason=stop), chat_chunk(None), "[DONE]"],
        ),
    )
    wire_openai_extraction(monkeypatch, wire)
    embedder = TestMemoryEmbedder()
    monkeypatch.setattr("mindroom.memory.config.create_configured_embedder", lambda *_args, **_kwargs: embedder)
    async with wire.client:
        if expected is not None:
            result = await add_agent_memory("Remember a private fact", "one", config, paths)
            assert result is not None
            assert result.status == "created"
            assert [fact["memory"] for fact in await _agent_facts(config)] == [expected]
        else:
            with pytest.raises(ValueError, match="invalid or incomplete facts"):
                await add_agent_memory("Remember a private fact", "one", config, paths)
            assert not list(paths.storage_root.rglob("facts.sqlite3"))
    assert len(wire.requests) == 1
    assert wire.body()["response_format"] == {"type": "json_object"}
    assert [purpose for purpose, _ in embedder.calls] == (["query", "document"] if expected is not None else ["query"])
    rows = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True).request_breakdown
    assert rows is not None
    [row] = [row for row in rows if row.kind == "memory_extraction"]
    assert row.totals.total_tokens == 49


@pytest.mark.asyncio
async def test_cancelled_model_never_admits_a_late_write(config: Config) -> None:
    """A cancelled or late model completion cannot write while storage is handed off."""
    paths = runtime_paths_for(config)
    entered, release = asyncio.Event(), asyncio.Event()

    async def paused() -> None:
        entered.set()
        # A provider can finish a response even when its caller is no longer interested.
        with suppress(asyncio.CancelledError):
            await release.wait()

    model = ScriptedModel([[Await(paused), *answer('{"memory":[{"text":"Never write this"}]}')]])
    async with offline_vector_memory(model):
        task = asyncio.create_task(add_agent_memory("Pending", "one", config, paths))
        async with asyncio.timeout(5):
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert not list(paths.storage_root.rglob("facts.sqlite3"))


@pytest.mark.asyncio
async def test_cancelled_admitted_sqlite_write_drains_before_return(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A writer already admitted to SQLite closes before cancellation completes."""
    paths = runtime_paths_for(config)
    entered, release = threading.Event(), threading.Event()
    pause_insert_facts(monkeypatch, entered, release)
    async with offline_vector_memory():
        task = asyncio.create_task(add_agent_memory("Durable fact", "one", config, paths))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            task.cancel()
            assert not (await asyncio.wait({task}, timeout=0.01))[0]
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert [row["memory"] for row in await _agent_facts(config)] == ["Durable fact"]


@pytest.mark.asyncio
async def test_concurrent_adds_of_the_same_fact_deduplicate_at_commit(config: Config) -> None:
    """Both writers saw an empty store before extraction; only one commits the shared text."""
    paths = runtime_paths_for(config)
    barrier = asyncio.Barrier(2)

    async def both_extracting() -> None:
        await barrier.wait()

    turn = [Await(both_extracting), *answer('{"memory":[{"text":"One durable fact"}]}')]
    async with offline_vector_memory(ScriptedModel([turn, turn])), asyncio.timeout(5):
        first, second = await asyncio.gather(
            add_agent_memory("First note", "one", config, paths),
            add_agent_memory("Second note", "one", config, paths),
        )
    assert first is not None
    assert second is not None
    assert {first.status, second.status} == {"created", "duplicate"}
    assert [row["memory"] for row in await _agent_facts(config)] == ["One durable fact"]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["list", "search"])
@pytest.mark.parametrize("limit", [-1, True, 1.5])
async def test_vector_list_and_search_reject_invalid_limits_before_io(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    limit: int,
) -> None:
    """Only non-negative integer result bounds are admitted to the built-in vector backend."""
    paths = runtime_paths_for(config)
    monkeypatch.setattr(
        "mindroom.memory._vector_backend.ensure_vector_dependencies",
        lambda *_: pytest.fail("preflight"),
    )
    monkeypatch.setattr("mindroom.memory._vector_backend._visible_stores", lambda *_: pytest.fail("store resolution"))
    call = (
        list_all_agent_memories("one", config, paths, limit=limit)
        if operation == "list"
        else search_agent_memories("Launch", "one", config, paths, limit=limit)
    )
    with pytest.raises(ValueError, match="limit must be a non-negative integer"):
        await call


@pytest.mark.asyncio
async def test_prompt_recall_degrades_for_a_legacy_mem0_only_embedder(tmp_path: Path) -> None:
    """An unsupported legacy embedder must not abort standard prompt assembly, even on an empty store."""
    config = Config(
        agents={"general": AgentConfig(display_name="General")},
        memory={"backend": "mem0", "embedder": {"provider": "gemini", "config": {"model": "gemini-embedding-2"}}},
    )
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})

    prompt = await build_memory_prompt_parts("What did we decide?", "general", config, paths)

    assert "Semantic memory search is unavailable this turn" in prompt.transient_turn_context
    assert "Unsupported memory.embedder.provider" in prompt.transient_turn_context


@pytest.mark.asyncio
async def test_recall_keeps_three_hits_but_explicit_search_respects_five(config: Config) -> None:
    """Automatic prompt recall stays smaller than an explicit memory search."""
    paths = runtime_paths_for(config)
    async with offline_vector_memory():
        for i in range(6):
            await add_agent_memory(f"Launch fact {i}", "one", config, paths)
        prompt = await build_memory_prompt_parts("Launch", "one", config, paths)
        explicit = await search_agent_memories("Launch", "one", config, paths, limit=5)
        assert not (await search_agent_memories("Launch", "one", config, paths, limit=0)).results
        assert not await list_all_agent_memories("one", config, paths, limit=0)
    assert prompt.transient_turn_context.count("Launch fact ") == 3
    assert len(explicit.results) == 5


@pytest.mark.asyncio
async def test_vector_update_does_not_publish_a_stale_width_failure(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A store write already in flight cannot publish failure after a credential rotation."""
    paths = runtime_paths_for(config)
    async with offline_vector_memory():
        await add_agent_memory("Existing fact", "one", config, paths)
        [row] = await _agent_facts(config)

        def rotate_then_fail(*_args: object) -> bool:
            assert reset_embedder_health_generation().record("refreshed credential failure")
            msg = "old vector width does not match"
            raise EmbedderRequestError(msg)

        monkeypatch.setattr(vector_store.VectorStore, "update", rotate_then_fail)
        try:
            with pytest.raises(EmbedderRequestError, match="old vector width"):
                await update_agent_memory(row["id"], "Updated fact", "one", config, paths)
            assert get_embedder_failure() == "refreshed credential failure"
        finally:
            reset_embedder_health_generation()
