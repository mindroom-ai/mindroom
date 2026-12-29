"""The auto-flush worker turns the new finished turns of file-memory conversations into daily notes, once each."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock, patch

import pytest
from structlog.testing import capture_logs

from mindroom import requester_identity
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.database import StoreDatabaseConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.config.resolution import memory_backend
from mindroom.constants import TURN_RESTRICTIONS_KEY, resolve_runtime_paths
from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.durable_write import write_json_file_durable
from mindroom.history import session_runs
from mindroom.hooks.enrichment import render_enrichment_block
from mindroom.hooks.types import EnrichmentItem
from mindroom.knowledge import refresh_scheduler
from mindroom.llm.errors import ModelSafeguardRefusal, ProviderError
from mindroom.llm.messages import Message
from mindroom.llm.provider import UsageReported
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.memory import auto_flush, legacy_auto_flush
from mindroom.memory.auto_flush import MemoryAutoFlushService, _MemoryAutoFlushWorker
from mindroom.memory.functions import add_agent_memory, append_agent_daily_memory, list_all_agent_memories
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.prompt_message_tags import render_msg_tag
from mindroom.providers import registry
from mindroom.run_metadata_keys import HOOK_SOURCE_RUN_METADATA_KEY, MATRIX_EVENT_ID_METADATA_KEY
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.schema import quote_identifier
from mindroom.session_storage.store import LoggedRun
from mindroom.session_storage.types import ConversationSession
from mindroom.storage_format import finalize_storage_format
from mindroom.tool_system.runtime_context import detached_tool_scope
from mindroom.tool_system.worker_routing import (
    ToolExecutionIdentity,
    agent_workspace_root_path,
    build_requester_execution_identity,
    private_instance_scope_root_path,
    resolve_worker_key,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer
from tests.history_helpers import unreadable_conversations
from tests.providers.gemini_ollama_support import build_adapter as build_gemini_adapter
from tests.providers.gemini_ollama_support import gemini_sse
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths
from tests.support.postgres import postgres_schema_target
from tests.support.sessions import seed_session
from tests.support.turn_mocks import install_model_providers
from tests.test_generated_agents import CO_OWNER, OWNER, _load, _personal, _with_template

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    import httpx

    from mindroom.constants import RuntimePaths
    from mindroom.contacts.store import ContactStatus
    from mindroom.history.session_runs import DueConversation, RedactedEventIds
    from mindroom.memory.shared import MemoryResult
    from mindroom.session_storage.store import ConversationStore

T0 = 1_760_000_000
ROOM = "!room:example.org"
ALICE = "@alice:example.org"
BOB = "@bob:example.org"


def _thread(name: str, room: str = ROOM) -> str:
    return f"{room}:${name}"


def _config(tmp_path: Path, *, agents: dict[str, AgentConfig] | None = None, **auto_flush_settings: object) -> Config:
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MATRIX_HOMESERVER": "http://localhost:8008", "MINDROOM_NAMESPACE": ""},
    )
    return bind_runtime_paths(
        Config(
            agents=agents or {"general": AgentConfig(display_name="General", role="General assistant", rooms=[])},
            memory={"backend": "file", "auto_flush": {"enabled": True, "idle_seconds": 1, **auto_flush_settings}},
        ),
        runtime_paths,
    )


def _private_config(tmp_path: Path, **auto_flush_settings: object) -> Config:
    agents = {
        "mind": AgentConfig(
            display_name="Mind",
            role="Persistent private assistant",
            rooms=[],
            memory_backend="file",
            private=AgentPrivateConfig(per="user", root="mind_data"),
        ),
    }
    return _config(tmp_path, agents=agents, **auto_flush_settings)


def _requester(config: Config, requester_id: str, agent: str = "mind") -> ToolExecutionIdentity:
    return build_requester_execution_identity(
        agent_name=agent,
        runtime_paths=runtime_paths_for(config),
        requester_id=requester_id,
    )


def _run(
    run_id: str,
    session_id: str,
    created_at: int,
    *,
    status: RunStatus = RunStatus.completed,
    hook_source: str | None = None,
    messages: list[Message] | None = None,
) -> RunRecord:
    metadata: dict[str, object] = {
        "room_id": session_id.rsplit(":$", 1)[0],
        "requester_id": ALICE,
        MATRIX_EVENT_ID_METADATA_KEY: f"$event-{run_id}",
    }
    if hook_source is not None:
        metadata[HOOK_SOURCE_RUN_METADATA_KEY] = hook_source
    return RunRecord(
        run_id=run_id,
        session_id=session_id,
        agent_id="general",
        created_at=created_at,
        status=status,
        metadata=metadata,
        messages=messages
        or [
            Message(role="user", content=f"question {run_id}", created_at=created_at),
            Message(role="assistant", content=f"answer {run_id}", created_at=created_at),
        ],
    )


def _seed(
    config: Config,
    session_id: str,
    runs: list[RunRecord],
    *,
    agent: str = "general",
    identity: ToolExecutionIdentity | None = None,
    updated_at: int | None = None,
) -> None:
    """Store a conversation, last updated a second after its newest run unless told otherwise."""
    storage = create_session_storage(agent, config, runtime_paths_for(config), execution_identity=identity)
    for run in runs:
        run.agent_id = agent
    seed_session(storage, ConversationSession(session_id=session_id, kind="agent", owner_id=agent, runs=runs))
    newest = max((run.created_at or 0 for run in runs), default=T0)
    with storage.transaction(write=True) as connection:
        connection.execute(
            f"UPDATE {quote_identifier(storage.names.sessions)} SET updated_at = ? WHERE session_id = ?",  # noqa: S608
            (updated_at if updated_at is not None else newest + 1, session_id),
        )


async def _no_redactions(agent_name: str, room_id: str, event_ids: tuple[str, ...]) -> frozenset[str] | None:
    del agent_name, room_id, event_ids
    return frozenset()


@dataclass
class _Clock:
    now: float = T0

    def __call__(self) -> float:
        return self.now


@dataclass
class _Extractor:
    """Stands in for the extraction model, recording what each call was given."""

    summary: str | None = "important decision"
    error: Exception | None = None
    clock: _Clock | None = None
    # Seconds an extraction takes on the clock.
    takes: float = 0
    calls: list[dict[str, object]] = field(default_factory=list)

    async def __call__(self, **kwargs: object) -> str | None:
        self.calls.append(kwargs)
        if self.clock is not None:
            self.clock.now += self.takes
        if self.error is not None:
            raise self.error
        return self.summary

    def lines(self) -> list[list[str]]:
        return [cast("list[str]", call["lines"]) for call in self.calls]


def _lines(*run_ids: str) -> list[str]:
    return [line for run_id in run_ids for line in (f"{ALICE}: question {run_id}", f"assistant: answer {run_id}")]


def _worker(
    config: Config,
    clock: _Clock,
    redacted_event_ids: RedactedEventIds = _no_redactions,
) -> _MemoryAutoFlushWorker:
    plan = auto_flush._FlushPlan.build(config)
    return _MemoryAutoFlushWorker(
        runtime_paths=runtime_paths_for(config),
        redacted_event_ids=redacted_event_ids,
        plan_provider=lambda: plan,
        logging_config_provider=lambda: config,
        clock=clock,
    )


def _publish_worker_config(worker: _MemoryAutoFlushWorker, config: Config) -> None:
    """Publish a new plan like the service does on config sync."""
    plan = auto_flush._FlushPlan.build(config)
    worker.plan_provider = lambda: plan
    worker.logging_config_provider = lambda: config


def _notes(root: Path) -> list[str]:
    """Return every daily-note entry under a workspace."""
    return [
        line
        for path in sorted((root / "memory").rglob("*.md"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _general_notes(tmp_path: Path) -> list[str]:
    return _notes(agent_workspace_root_path(tmp_path, "general"))


def _entry(tmp_path: Path, session_id: str) -> dict[str, object]:
    state = json.loads((tmp_path / "tracking" / "memory_auto_flush.json").read_text(encoding="utf-8"))
    return next(conversations[session_id] for conversations in state["scopes"].values() if session_id in conversations)


@contextmanager
def _deny_owner_record(blocked: Path) -> Iterator[None]:
    from mindroom.private_storage import private_instance_identity_store  # noqa: PLC0415

    load = private_instance_identity_store.load_private_instance_record_payload

    def denied_owner(path: Path, *, dir_fd_root: Path | None = None) -> object | None:
        if dir_fd_root is not None and dir_fd_root / path == blocked:
            msg = "owner record could not be read"
            raise PermissionError(msg)
        return load(path, dir_fd_root=dir_fd_root)

    with patch.object(private_instance_identity_store, "load_private_instance_record_payload", denied_owner):
        yield


@contextmanager
def _deny_path_operation(
    blocked: Path,
    operation: str = "lstat",
    message: str = "owner record could not be read",
) -> Iterator[None]:
    original = getattr(type(blocked), operation)

    def denied(path: Path, **kwargs: object) -> object:
        if path == blocked:
            raise PermissionError(message)
        return original(path, **kwargs)

    with patch.object(type(blocked), operation, denied):
        yield


@pytest.fixture
def extractor(monkeypatch: pytest.MonkeyPatch) -> _Extractor:
    """Replace the extraction model call."""
    fake = _Extractor()
    monkeypatch.setattr(auto_flush, "_extract_memory_summary", fake)
    return fake


async def _started(
    config: Config,
    clock: _Clock | None = None,
    redacted_event_ids: RedactedEventIds = _no_redactions,
) -> _MemoryAutoFlushWorker:
    """Return a worker whose first pass ran at T0, which starts auto-flush, with its clock moved past every seeded turn."""
    clock = _Clock() if clock is None else clock
    worker = _worker(config, clock, redacted_event_ids)
    await worker._run_cycle()
    clock.now = T0 + 1000
    return worker


@pytest.mark.asyncio
async def test_the_first_pass_removes_the_old_queue_and_flushes_only_later_turns(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """Upgrading deletes the push-model queue, and a conversation's turns from before auto-flush started stay unflushed."""
    config = _config(tmp_path)
    (tmp_path / "memory_flush_state.json").write_text('{"version": 1, "sessions": {}}', encoding="utf-8")
    (tmp_path / "memory_flush_state.json.tmp").write_text("{", encoding="utf-8")
    session = _thread("t1")
    old = _run("old", session, T0 - 50)
    _seed(config, session, [old])

    worker = await _started(config)

    assert not (tmp_path / "memory_flush_state.json").exists()
    assert not (tmp_path / "memory_flush_state.json.tmp").exists()
    assert extractor.calls == []

    _seed(config, session, [old, _run("new", session, T0 + 10)])
    await worker._run_cycle()

    assert extractor.lines() == [_lines("new")]
    [note] = _general_notes(tmp_path)
    assert note.startswith("- [id=")
    assert note.endswith(f"] [auto_flush:{session}@2] important decision")


@pytest.mark.asyncio
async def test_each_private_instance_flushes_into_its_own_memory(tmp_path: Path, extractor: _Extractor) -> None:
    """Every requester's private instance is its own scope, with its own identity, memory, and per-scope cap."""
    config = _private_config(tmp_path, batch={"max_sessions_per_cycle": 2, "max_sessions_per_agent_per_cycle": 1})
    worker = await _started(config)
    alice, bob = _requester(config, ALICE), _requester(config, BOB)
    # Instances share their agent's start, so one first listed long after it keeps every turn since.
    _seed(config, _thread("a"), [_run("a1", _thread("a"), T0 + 10)], agent="mind", identity=alice)
    _seed(config, _thread("b"), [_run("b1", _thread("b"), T0 + 10)], agent="mind", identity=bob)

    await worker._run_cycle()

    assert sorted(
        cast("ToolExecutionIdentity", call["execution_identity"]).requester_id for call in extractor.calls
    ) == [
        ALICE,
        BOB,
    ]
    for identity, name in ((alice, "a"), (bob, "b")):
        worker_key = resolve_worker_key("user", identity, agent_name="mind")
        assert worker_key is not None
        [note] = _notes(private_instance_scope_root_path(tmp_path, worker_key) / "mind" / "mind_data")
        assert f"[auto_flush:{_thread(name)}@1] important decision" in note


@pytest.mark.asyncio
@pytest.mark.parametrize("unseen", [False, True])
async def test_idle_cycles_open_nothing_and_a_write_opens_only_its_private_scope(
    tmp_path: Path,
    extractor: _Extractor,
    unseen: bool,
) -> None:
    """Idle scopes drop out; a requester need not have existed when startup reconciled."""
    config = _private_config(tmp_path)
    paths = runtime_paths_for(config)
    alice, bob = _requester(config, ALICE), _requester(config, BOB)
    create_session_storage("mind", config, paths, alice)
    if not unseen:
        create_session_storage("mind", config, paths, bob)
    worker = await _started(config)
    other_config = _private_config(tmp_path / "other-runtime")
    session = _thread("active")

    with (
        patch.object(auto_flush, "discover_agent_instances", wraps=requester_identity.discover_agent_instances) as scan,
        patch.object(auto_flush, "create_session_storage", wraps=create_session_storage) as open_store,
        patch.object(worker, "_load_state", wraps=worker._load_state) as load_state,
        patch.object(auto_flush, "memory_backend", wraps=memory_backend) as backend,
        patch.object(Config, "model_dump", autospec=True, side_effect=Config.model_dump) as serialize,
    ):
        _seed(
            other_config,
            session,
            [_run("elsewhere", session, T0 + 5)],
            agent="mind",
            identity=_requester(other_config, ALICE),
        )
        await worker._run_cycle()
        open_store.assert_not_called()
        load_state.assert_not_called()

        _seed(config, session, [_run("b1", session, T0 + 10)], agent="mind", identity=bob)
        await worker._run_cycle()
        await worker._run_cycle()

    scan.assert_not_called()
    backend.assert_not_called()
    serialize.assert_not_called()
    open_store.assert_called_once_with("mind", config, paths, execution_identity=bob)
    load_state.assert_called_once()
    assert extractor.lines() == [_lines("b1")]


@pytest.mark.asyncio
async def test_postgres_private_scope_flushes_at_startup_and_after_committed_activity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extractor: _Extractor,
    postgres_journal_url: str,
) -> None:
    """Discover a PostgreSQL-only private store once, then revisit it on the next committed turn."""
    target = postgres_schema_target(postgres_journal_url, prefix="auto_flush")
    config = _private_config(tmp_path)
    paths = runtime_paths_for(config)
    paths = replace(paths, process_env={**paths.process_env, "TEST_DATABASE_URL": target.database_url})
    config.session_storage = StoreDatabaseConfig(
        backend="postgres",
        database_url_env="TEST_DATABASE_URL",
        postgres_schema=target.schema,
    )
    config = bind_runtime_paths(config, paths)
    queue = tmp_path / "memory_flush_state.json"
    queue.write_text("{}", encoding="utf-8")
    clock = _Clock()
    await _worker(config, clock)._run_cycle()
    assert queue.is_file()  # The PostgreSQL worker must not discard deferred SQLite migration inputs.

    identity = _requester(config, ALICE)
    storage = create_session_storage("mind", config, paths, identity)
    namespace = storage.sequence_namespace
    assert namespace is not None
    session_id = _thread("postgres")
    session = ConversationSession(session_id=session_id, kind="agent", owner_id="mind")
    monkeypatch.setattr("mindroom.session_storage.store.time", clock)

    def save(run_id: str) -> None:
        clock.now += 10
        run = _run(run_id, session_id, int(clock.now))
        run.agent_id = "mind"
        assert storage.save_run(session, run, record_usage=False) == "written"

    save("before-restart")
    worker = _worker(config, clock)  # No in-process notification tells this worker about the first save.
    await worker._run_cycle()
    assert not extractor.calls  # Still inside this turn's idle window.
    clock.now += 1
    await worker._run_cycle()
    assert extractor.lines() == [_lines("before-restart")]

    save("after-restart")
    clock.now += 1
    await worker._run_cycle()
    await worker._run_cycle()
    assert extractor.lines() == [_lines("before-restart"), _lines("after-restart")]
    assert _entry(tmp_path, session_id)["seq"] == 2
    worker_key = resolve_worker_key("user", identity, agent_name="mind")
    assert worker_key is not None
    notes = _notes(private_instance_scope_root_path(tmp_path, worker_key) / "mind" / "mind_data")
    assert [note.split("] ", 1)[1] for note in notes] == [
        f"[auto_flush_pg:{namespace}:{session_id}@{seq}] important decision" for seq in (1, 2)
    ]
    assert not storage.path.exists()


@pytest.mark.asyncio
async def test_a_write_does_not_schedule_an_unverified_private_instance(tmp_path: Path, extractor: _Extractor) -> None:
    """A private scope with pre-existing data but no primary owner record stays undiscoverable."""
    config = _private_config(tmp_path)
    worker = await _started(config)
    alice = _requester(config, ALICE)
    worker_key = resolve_worker_key("user", alice, agent_name="mind")
    assert worker_key is not None
    (private_instance_scope_root_path(tmp_path, worker_key) / "mind").mkdir(parents=True)
    session = _thread("unverified")
    _seed(config, session, [_run("r1", session, T0 + 10)], agent="mind", identity=alice)

    with patch.object(auto_flush, "create_session_storage", wraps=create_session_storage) as open_store:
        await worker._run_cycle()
    open_store.assert_not_called()
    assert not extractor.calls


@pytest.mark.asyncio
async def test_workspace_owner_backfill_flushes_existing_turns_for_all_agents_in_that_scope(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """A workspace-only access verifies the shared owner record without saving a turn."""
    config, clock = _private_config(tmp_path), _Clock()
    config.agents["peer"] = config.agents["mind"].model_copy(update={"display_name": "Peer"})
    (await _started(config, clock))._unsubscribe()
    paths = runtime_paths_for(config)
    alice = _requester(config, ALICE)
    worker_key = resolve_worker_key("user", alice, agent_name="mind")
    assert worker_key is not None
    scope_root = private_instance_scope_root_path(tmp_path, worker_key)
    for agent in config.agents:
        session = _thread(agent)
        _seed(config, session, [_run(agent, session, T0 + 10)], agent=agent, identity=_requester(config, ALICE, agent))
    # Older releases wrote this record in the workspace tree instead of tracking.
    record = tmp_path / "tracking" / scope_root.relative_to(tmp_path) / ".mindroom-private-instance.json"
    scope_root.mkdir(parents=True, exist_ok=True)
    (scope_root / record.name).write_bytes(record.read_bytes())
    record.unlink()

    worker = _worker(config, clock)
    await worker._run_cycle()
    assert not extractor.calls

    resolve_agent_runtime("mind", config, paths, alice, create=True)
    await worker._run_cycle()
    await worker._run_cycle()

    assert extractor.lines() == [_lines("mind"), _lines("peer")]


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True], ids=["notified", "restart"])
async def test_private_scope_retries_owner_read_error(tmp_path: Path, extractor: _Extractor, restart: bool) -> None:
    """An owner read failure blocks only that scope, whether discovered or notified."""
    config, clock = _private_config(tmp_path), _Clock()
    worker = await _started(config, clock)
    if restart:
        worker._unsubscribe()
    paths = runtime_paths_for(config)
    alice, bob = _requester(config, ALICE), _requester(config, BOB)
    failed, healthy = _thread("private-a"), _thread("private-b")
    _seed(config, failed, [_run("r1", failed, T0 + 10)], agent="mind", identity=alice)
    _seed(config, healthy, [_run("r2", healthy, T0 + 10)], agent="mind", identity=bob)
    if restart:
        # The new worker must discover both turns without ever receiving their write notifications.
        worker = _worker(config, clock)
    worker_key = resolve_worker_key("user", alice, agent_name="mind")
    assert worker_key is not None
    relative_scope = private_instance_scope_root_path(tmp_path, worker_key).relative_to(tmp_path)
    owner_record = tmp_path / "tracking" / relative_scope / ".mindroom-private-instance.json"

    with (
        patch.object(auto_flush, "create_session_storage", wraps=create_session_storage) as open_store,
        patch.object(auto_flush, "discover_agent_instances", wraps=requester_identity.discover_agent_instances) as scan,
    ):
        with _deny_owner_record(owner_record):
            await worker._run_cycle()
            await worker._run_cycle()
        open_store.assert_called_once_with("mind", config, paths, execution_identity=bob)
        assert extractor.lines() == [_lines("r2")]
        open_store.reset_mock()

        await worker._run_cycle()
        await worker._run_cycle()

    assert scan.call_count == (3 if restart else 0)
    open_store.assert_called_once_with("mind", config, paths, execution_identity=alice)
    assert extractor.lines() == [_lines("r2"), _lines("r1")]


@pytest.mark.asyncio
async def test_a_write_during_extraction_wins_over_a_later_deadline(
    tmp_path: Path,
    extractor: _Extractor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A thread committing while a scope is being processed can make it immediately eligible again."""
    config, clock = _config(tmp_path), _Clock()
    worker = await _started(config, clock)
    first, later, busy = _thread("first"), _thread("later"), _thread("busy")
    _seed(config, first, [_run("r1", first, T0 + 10)])
    _seed(config, busy, [_run("r3", busy, T0 + 20)], updated_at=int(clock.now))

    async def extract_and_write(**kwargs: object) -> str | None:
        if not extractor.calls:
            await asyncio.to_thread(_seed, config, later, [_run("r2", later, T0 + 15)])
        return await extractor(**kwargs)

    monkeypatch.setattr(auto_flush, "_extract_memory_summary", extract_and_write)
    await worker._run_cycle()
    assert extractor.lines() == [_lines("r1")]
    await worker._run_cycle()
    assert extractor.lines() == [_lines("r1"), _lines("r2")]
    clock.now += 1
    await worker._run_cycle()
    assert extractor.lines() == [_lines("r1"), _lines("r2"), _lines("r3")]


@pytest.mark.asyncio
async def test_reload_reconciles_a_new_agent_without_a_new_write(tmp_path: Path, extractor: _Extractor) -> None:
    """A newly enabled scope can already have conversations when config changes."""
    config = _config(tmp_path)
    reloaded = bind_runtime_paths(
        config.model_copy(update={"agents": {**config.agents, "other": AgentConfig(display_name="Other", rooms=[])}}),
        runtime_paths_for(config),
    )
    session = _thread("preexisting")
    recent = T0 + 1000 - config.memory.auto_flush.flush_interval_seconds // 2
    _seed(reloaded, session, [_run("r1", session, recent)], agent="other")
    worker = await _started(config)
    await worker._run_cycle()
    assert not extractor.calls

    _publish_worker_config(worker, reloaded)
    await worker._run_cycle()

    assert extractor.lines() == [_lines("r1")]


@pytest.mark.asyncio
async def test_an_agent_switched_to_file_memory_flushes_only_turns_since_the_previous_pass(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """An agent first seen after the start begins one pass before it was seen, so its older history is never flushed."""
    agents = {
        "general": AgentConfig(display_name="General", rooms=[], memory_backend="file"),
        "other": AgentConfig(display_name="Other", rooms=[], memory_backend="mem0"),
    }
    config, clock = _config(tmp_path, agents=agents), _Clock()
    worker = await _started(config, clock)
    clock.now = T0 + 90 * 86_400
    interval = config.memory.auto_flush.flush_interval_seconds
    session = _thread("t1")
    older = [_run(f"m{index}", session, T0 + 100 + index) for index in range(3)]
    recent = _run("recent", session, int(clock.now) - interval // 2)
    _seed(config, session, [*older, recent], agent="other", updated_at=int(clock.now) - 10)
    stale = _thread("stale")
    _seed(config, stale, [_run("s1", stale, T0 + 200)], agent="other")
    config.agents["other"].memory_backend = "file"
    _publish_worker_config(worker, config)

    await worker._run_cycle()

    assert extractor.lines() == [_lines("recent")]
    # A conversation last updated before the scope's start is not even read.
    with pytest.raises(StopIteration):
        _entry(tmp_path, stale)


@pytest.mark.asyncio
async def test_a_conversation_updated_in_the_start_second_is_flushed(tmp_path: Path, extractor: _Extractor) -> None:
    """Update times are whole seconds, so a turn finished just after the start, in the same second, still counts."""
    config, clock = _config(tmp_path), _Clock()
    clock.now = T0 + 0.5
    worker = _worker(config, clock)
    await worker._run_cycle()
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0)], updated_at=T0)
    clock.now = T0 + 1000

    await worker._run_cycle()

    assert extractor.lines() == [_lines("r1")]


@pytest.mark.asyncio
async def test_conversations_without_matrix_turns_leave_the_pass_to_others(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """A conversation with nothing to flush, such as one through the OpenAI-compatible API, takes no place in a pass."""
    config = _config(tmp_path, batch={"max_sessions_per_agent_per_cycle": 1})
    worker = await _started(config)
    for index in range(3):
        api_session = f"api-{index}"
        api_run = _run(f"x{index}", api_session, T0 + 10 + index)
        cast("dict[str, object]", api_run.metadata).pop("room_id")
        _seed(config, api_session, [api_run])
    automation = _thread("automation")
    _seed(config, automation, [_run("auto", automation, T0 + 20, hook_source="automation/daily")])
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0 + 30)])

    await worker._run_cycle()
    await worker._run_cycle()

    assert extractor.lines() == [_lines("r1")]
    assert _entry(tmp_path, "api-0")["updated_at"] == T0 + 11


@pytest.mark.asyncio
async def test_an_agent_keeps_the_start_it_was_first_seen_with(tmp_path: Path, extractor: _Extractor) -> None:
    """The start of a newly seen agent is saved, so a late next pass still flushes the turns made since it appeared."""
    agents = {
        "general": AgentConfig(display_name="General", rooms=[], memory_backend="file"),
        "other": AgentConfig(display_name="Other", rooms=[], memory_backend="mem0"),
    }
    config, clock = _config(tmp_path, agents=agents), _Clock()
    worker = await _started(config, clock)
    config.agents["other"].memory_backend = "file"
    _publish_worker_config(worker, config)
    await worker._run_cycle()
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, int(clock.now) + 10)], agent="other")

    clock.now += 3 * config.memory.auto_flush.flush_interval_seconds
    await worker._run_cycle()

    assert extractor.lines() == [_lines("r1")]


@pytest.mark.asyncio
async def test_a_retry_after_a_failed_progress_write_never_writes_a_note_twice(
    tmp_path: Path,
    extractor: _Extractor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A note written before its progress could be saved is found again, even when newer turns arrived since."""
    config = _config(tmp_path)
    worker = await _started(config)
    session = _thread("t1")
    first = _run("r1", session, T0 + 10)
    _seed(config, session, [first])
    real_write = write_json_file_durable
    failed = False

    def first_progress_write_fails(path: Path, payload: object, **kwargs: object) -> None:
        nonlocal failed
        if extractor.calls and not failed:
            failed = True
            msg = "disk full"
            raise OSError(msg)
        real_write(path, payload, **kwargs)

    monkeypatch.setattr(auto_flush, "write_json_file_durable", first_progress_write_fails)

    await worker._run_cycle()
    assert extractor.lines() == [_lines("r1")]
    with pytest.raises(StopIteration):
        _entry(tmp_path, session)

    _seed(config, session, [first, _run("r2", session, T0 + 20)])
    await worker._run_cycle()

    assert extractor.lines() == [_lines("r1"), _lines("r2")]
    notes = _general_notes(tmp_path)
    assert [note.split("] ", 1)[1] for note in notes] == [
        f"[auto_flush:{session}@1] important decision",
        f"[auto_flush:{session}@2] important decision",
    ]
    await worker._run_cycle()
    assert len(extractor.calls) == 2


@pytest.mark.asyncio
async def test_automation_turns_are_skipped_while_other_turns_in_the_thread_are_flushed(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """An automation's maintenance turn is not memory; a person's turn or another hook's turn in the thread is."""
    config = _config(tmp_path)
    worker = await _started(config)
    session = _thread("t1")
    _seed(
        config,
        session,
        [
            _run("dream", session, T0 + 10, hook_source="automation/dreaming"),
            _run("person", session, T0 + 20),
            _run("digest", session, T0 + 30, hook_source="digest:message:received"),
            _run("curate", session, T0 + 40, hook_source="automation/prompt_curation"),
        ],
    )

    await worker._run_cycle()
    assert extractor.lines() == [_lines("person", "digest")]

    # A pass whose new turns are all automation turns moves past them without extracting.
    only_automation = _thread("t2")
    _seed(config, only_automation, [_run("weekly", only_automation, T0 + 50, hook_source="automation/weekly")])
    await worker._run_cycle()
    assert len(extractor.calls) == 1
    assert _entry(tmp_path, only_automation)["seq"] == 5
    assert _entry(tmp_path, session)["seq"] == 4


@pytest.mark.asyncio
async def test_a_stopped_turn_flushes_the_earlier_reply_its_thread_context_held_but_not_its_rendered_answer(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """A stopped turn's row keeps the agent's earlier reply its thread context carried, which is the agent's words."""
    config = _config(tmp_path)
    worker = await _started(config)
    session = _thread("t1")
    stopped = _run(
        "stopped",
        session,
        T0 + 10,
        messages=[
            Message(role="assistant", content="\n\nAtlas moved to Monday.", created_at=T0 + 10),
            Message(role="user", content="question stopped", created_at=T0 + 10),
            Message(role="assistant", content="Partial\n\n(turn stopped before completion)", created_at=T0 + 10),
        ],
    )
    assert stopped.metadata is not None
    stopped.metadata["mindroom_replay_state"] = "interrupted"
    _seed(config, session, [stopped])

    await worker._run_cycle()

    assert extractor.lines() == [["assistant: Atlas moved to Monday.", f"{ALICE}: question stopped"]]


@pytest.mark.asyncio
async def test_a_redacted_turn_stays_out_and_an_agent_that_cannot_tell_waits_unbudgeted(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """A turn derived from a redacted event is never flushed, nor are later ones; an agent that cannot tell waits."""
    agents = {
        "general": AgentConfig(display_name="General", rooms=[]),
        "other": AgentConfig(display_name="Other", rooms=[]),
    }
    config = _config(tmp_path, agents=agents, batch={"max_sessions_per_cycle": 1})
    knows_redactions = False

    async def redacted(agent_name: str, room_id: str, event_ids: tuple[str, ...]) -> frozenset[str] | None:
        del room_id, event_ids
        return None if agent_name == "other" and not knows_redactions else frozenset({"$event-gone"})

    worker = await _started(config, redacted_event_ids=redacted)
    # The second pass starts with the second agent, whose bot cannot tell, so its waiting must leave budget.
    waiting = _thread("w")
    _seed(config, waiting, [_run("w1", waiting, T0 + 5)], agent="other")
    session = _thread("t1")
    _seed(
        config,
        session,
        [_run("kept", session, T0 + 10), _run("gone", session, T0 + 20), _run("later", session, T0 + 30)],
    )

    await worker._run_cycle()

    assert extractor.lines() == [_lines("kept")]
    assert _entry(tmp_path, session)["seq"] == 1
    with pytest.raises(StopIteration):
        _entry(tmp_path, waiting)

    knows_redactions = True
    await worker._run_cycle()
    assert extractor.lines() == [_lines("kept"), _lines("w1")]


@pytest.mark.asyncio
async def test_a_conversation_whose_redactions_cannot_be_checked_backs_off_without_blocking_the_agent(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """A failing redaction lookup backs off one conversation like a failed read, and the agent's others still flush."""
    config, clock = _config(tmp_path, stale_ttl_seconds=3600), _Clock()
    broken_room = "!broken:example.org"

    async def redacted(agent_name: str, room_id: str, event_ids: tuple[str, ...]) -> frozenset[str] | None:
        del agent_name, event_ids
        if room_id == broken_room:
            msg = "journal read failed"
            raise RuntimeError(msg)
        return frozenset()

    worker = await _started(config, clock, redacted_event_ids=redacted)
    broken = _thread("broken", broken_room)
    _seed(config, broken, [_run("b1", broken, T0 + 5)])
    cooldown = config.memory.auto_flush.retry_cooldown_seconds

    await worker._run_cycle()
    entry = _entry(tmp_path, broken)
    assert (entry["failures"], entry["retry_at"]) == (1, clock.now + cooldown)

    fine = _thread("fine")
    _seed(config, fine, [_run("f1", fine, T0 + 10)])
    clock.now += cooldown
    await worker._run_cycle()
    assert extractor.lines() == [_lines("f1")]
    assert _entry(tmp_path, broken)["failures"] == 2

    clock.now += 3600
    await worker._run_cycle()
    entry = _entry(tmp_path, broken)
    assert (entry["failures"], entry["updated_at"]) == (0, T0 + 6)


@pytest.mark.asyncio
async def test_a_stopped_turn_saved_completed_later_is_flushed(tmp_path: Path, extractor: _Extractor) -> None:
    """A stopped turn's record saved as completed after the conversation was caught up, without usage, is still read."""
    config, clock = _config(tmp_path), _Clock()
    worker = await _started(config, clock)
    session = _thread("t1")
    stopped = _run("stopped", session, T0 + 10, status=RunStatus.cancelled)
    _seed(config, session, [stopped])
    await worker._run_cycle()
    assert extractor.calls == []
    assert _entry(tmp_path, session)["updated_at"] == T0 + 11

    stopped.status = RunStatus.completed
    storage = create_session_storage("general", config, runtime_paths_for(config), execution_identity=None)
    conversation = ConversationSession(session_id=session, kind="agent", owner_id="general")
    assert storage.save_interrupted_record(conversation, stopped) == "written"
    clock.now = time.time() + 10
    await worker._run_cycle()

    assert extractor.lines() == [_lines("stopped")]


@pytest.mark.asyncio
async def test_a_turn_approved_after_the_turns_after_it_were_flushed_is_flushed_once(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """A turn that completes after its approval is flushed once, even when the turns after it were flushed first.

    It keeps its creation time, which is older than theirs, so reading turns in creation order would leave it behind.
    The approval here outlives the window the current settings give it, as when `timeout_days` was lowered meanwhile.
    """
    config, clock = _config(tmp_path), _Clock()
    worker = await _started(config, clock)
    session = _thread("t1")
    paused = _run("asks", session, T0 + 10, status=RunStatus.paused)
    after = _run("after", session, T0 + 20)
    _seed(config, session, [paused, after])
    clock.now = T0 + 10 + config.tool_approval.timeout_days * 86_400 + 3600
    await worker._run_cycle()
    assert extractor.lines() == [_lines("after")]

    paused.status = RunStatus.completed
    _seed(config, session, [paused, after], updated_at=int(clock.now) + 10)
    clock.now += 1000
    await worker._run_cycle()
    _seed(config, session, [paused, after], updated_at=int(clock.now) + 10)
    clock.now += 1000
    await worker._run_cycle()

    assert extractor.lines() == [_lines("after"), _lines("asks")]


def _approved_after_a_later_turn(config: Config, session: str) -> None:
    """Store ``P`` (created at T0 + 100), paused, then ``R`` (created at T0 + 200), then ``P`` completed.

    ``R`` takes place 2 and ``P`` place 3, after the turn it waited for.
    """
    paused = _run("P", session, T0 + 100, status=RunStatus.paused)
    _seed(config, session, [paused, _run("R", session, T0 + 200)])
    paused.status = RunStatus.completed
    _seed(config, session, [paused], updated_at=T0 + 201)


def _save_released_entry(
    tmp_path: Path,
    config: Config,
    session: str,
    marker: list[int | str],
    *,
    agent: str = "general",
) -> None:
    """Save the conversation's progress as the released auto-flush wrote it, behind the conversation's last update."""
    path = tmp_path / "tracking" / "memory_auto_flush.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    paths = runtime_paths_for(config)
    scope = auto_flush._flush_scope(config, paths, paths.storage_root, (agent, None))
    assert scope is not None
    released = {"updated_at": 0, "marker": marker, "failures": 0, "failing_since": 0, "retry_at": 0, "recheck_at": 0}
    state["scopes"].setdefault(scope.key, {})[session] = released
    path.write_text(json.dumps(state), encoding="utf-8")


@pytest.mark.asyncio
async def test_startup_migrates_healthy_private_cursor_despite_unreadable_sibling_owner(tmp_path: Path) -> None:
    """One unreadable owner must not prevent a verified private cursor from migrating or stamping the volume."""
    config = _private_config(tmp_path, enabled=False)
    paths = runtime_paths_for(config)
    alice, bob = _requester(config, ALICE), _requester(config, BOB)
    create_session_storage("mind", config, paths, execution_identity=alice)
    session = _thread("private-migrate")
    _seed(config, session, [_run("old", session, T0), _run("new", session, T0 + 1)], agent="mind", identity=bob)
    alice_key = resolve_worker_key("user", alice, agent_name="mind")
    bob_key = resolve_worker_key("user", bob, agent_name="mind")
    assert alice_key is not None
    assert bob_key is not None
    alice_scope = private_instance_scope_root_path(tmp_path, alice_key).relative_to(tmp_path)
    bob_state = (private_instance_scope_root_path(tmp_path, bob_key) / "mind").relative_to(tmp_path).as_posix()
    progress = tmp_path / "tracking" / "memory_auto_flush.json"
    progress.write_text(json.dumps({"scopes": {bob_state: {session: {"marker": [T0, "old"]}}}}), encoding="utf-8")
    owner_record = progress.parent / alice_scope / ".mindroom-private-instance.json"

    blockers: list[str] = []
    with _deny_owner_record(owner_record):
        assert await auto_flush.migrate_legacy_auto_flush_state(paths, config, blockers=blockers) == 1

    assert _entry(tmp_path, session) == {"updated_at": 0, "seq": 1, "failures": 0, "failing_since": 0, "retry_at": 0}
    assert not blockers
    [volume] = finalize_storage_format(paths, blockers=blockers)
    assert volume.status == "current"
    assert volume.stamp_path.is_file()


@pytest.mark.asyncio
async def test_ambiguous_shared_workspace_flushes_only_the_fresh_session(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """A legacy cursor and stale null entry do not stop a fresh session in the same scope."""
    config = _config(
        tmp_path,
        agents={
            "agent_a": AgentConfig(display_name="Agent A", memory_backend="none"),
            "agent_a_": AgentConfig(display_name="Agent B", memory_backend="file"),
        },
    )
    paths = runtime_paths_for(config)
    worker = await _started(config)
    session = _thread("shared")
    _seed(config, session, [_run(f"old-{i}", session, T0 + i + 1) for i in range(12)], agent="agent_a")
    _save_released_entry(tmp_path, config, session, [T0 + 12, "old-11"], agent="agent_a")
    progress = paths.storage_root / "tracking" / "memory_auto_flush.json"
    state = json.loads(progress.read_bytes())
    original = {"stale": None, **state["scopes"]["agents/agent_a"]}
    state["scopes"]["agents/agent_a"] = original
    progress.write_text(json.dumps(state), encoding="utf-8")
    before = progress.read_bytes()
    blockers: list[str] = []
    assert await auto_flush.migrate_legacy_auto_flush_state(paths, config, blockers=blockers) == 0
    assert blockers == ["auto_flush: cannot verify the session database owner for agents/agent_a"]
    [volume] = finalize_storage_format(paths, blockers=blockers)
    assert not volume.stamp_path.exists()
    assert progress.read_bytes() == before

    _seed(config, session, [_run("new_b", session, T0 + 50)], agent="agent_a_")
    fresh = _thread("fresh")
    _seed(config, fresh, [_run("fresh_b", fresh, T0 + 51)], agent="agent_a_")
    await worker._run_cycle()

    assert extractor.lines() == [_lines("fresh_b")]
    actual = json.loads(progress.read_bytes())["scopes"]["agents/agent_a"]
    assert actual[session] == original[session]
    assert actual["stale"] is None
    assert "seq" in actual[fresh]

    blockers.clear()
    assert await auto_flush.migrate_legacy_auto_flush_state(paths, config, blockers=blockers) == 0
    assert blockers == ["auto_flush: cannot verify the session database owner for agents/agent_a"]
    assert not finalize_storage_format(paths, blockers=blockers)[0].stamp_path.exists()


@pytest.mark.asyncio
async def test_legacy_flush_retries_on_startup_after_a_sessions_directory_listing_error(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """A worker must not retry migration, even when the sessions directory is readable again."""
    config = _config(tmp_path)
    paths, clock = runtime_paths_for(config), _Clock()
    worker = await _started(config, clock)
    history, fresh = _thread("history"), _thread("fresh")
    _seed(config, history, [_run("covered", history, T0 + 10), _run("later", history, T0 + 20)])
    _save_released_entry(tmp_path, config, history, [T0 + 10, "covered"])
    original = _entry(tmp_path, history)
    _seed(config, fresh, [_run("fresh", fresh, T0 + 30)])
    sessions = create_session_storage("general", config, paths, None).path.parent

    blockers: list[str] = []
    with _deny_path_operation(sessions, "iterdir", "cannot list sessions"):
        assert await auto_flush.migrate_legacy_auto_flush_state(paths, config, blockers=blockers) == 0
    assert not finalize_storage_format(paths, blockers=blockers)[0].stamp_path.exists()
    await worker._run_cycle()
    worker._unsubscribe()
    assert extractor.lines() == [_lines("fresh")]
    assert _entry(tmp_path, history) == original

    blockers.clear()
    assert await auto_flush.migrate_legacy_auto_flush_state(paths, config, blockers=blockers) == 1
    assert not blockers
    assert finalize_storage_format(paths, blockers=blockers)[0].stamp_path.exists()
    restarted = _worker(config, clock)
    await restarted._run_cycle()
    restarted._unsubscribe()
    assert extractor.lines() == [_lines("fresh"), _lines("later")]
    assert _entry(tmp_path, history)["seq"] == 2


@pytest.mark.asyncio
async def test_released_progress_reads_only_the_turns_after_its_marker(tmp_path: Path, extractor: _Extractor) -> None:
    """A marker past ``R`` converts to its place in the log, so ``R`` and ``P`` are not read again and later turns are."""
    config = _config(tmp_path)
    worker = await _started(config)
    session = _thread("t1")
    _approved_after_a_later_turn(config, session)
    _save_released_entry(tmp_path, config, session, [T0 + 200, "R"])
    assert await auto_flush.migrate_legacy_auto_flush_state(runtime_paths_for(config), config) == 1

    await worker._run_cycle()
    assert extractor.calls == []
    assert _entry(tmp_path, session) == {
        "updated_at": T0 + 201,
        "seq": 3,
        "failures": 0,
        "failing_since": 0,
        "retry_at": 0,
    }

    _seed(config, session, [_run("N", session, T0 + 300)])
    await worker._run_cycle()

    assert extractor.lines() == [_lines("N")]


@pytest.mark.asyncio
async def test_a_released_note_keeps_its_turn_from_being_flushed_again(tmp_path: Path, extractor: _Extractor) -> None:
    """A released batch that flushed only ``P`` named it; ``R``, unflushed though placed before ``P``, is flushed alone."""
    config = _config(tmp_path)
    worker = await _started(config)
    session = _thread("t1")
    _approved_after_a_later_turn(config, session)
    append_agent_daily_memory(
        f"[auto_flush:{session}:P] P's fact",
        "general",
        config,
        runtime_paths_for(config),
    )
    _save_released_entry(tmp_path, config, session, [T0 + 100, "P"])
    assert await auto_flush.migrate_legacy_auto_flush_state(runtime_paths_for(config), config) == 1

    await worker._run_cycle()
    # Progress moves past ``P`` too, which the released note covers.
    assert _entry(tmp_path, session)["seq"] == 3
    _seed(config, session, [_run("N", session, T0 + 300)])
    await worker._run_cycle()

    assert extractor.lines() == [_lines("R"), _lines("N")]
    assert [note.split("] ", 1)[1] for note in _general_notes(tmp_path)] == [
        f"[auto_flush:{session}:P] P's fact",
        f"[auto_flush:{session}@2] important decision",
        f"[auto_flush:{session}@4] important decision",
    ]


@pytest.mark.asyncio
async def test_a_turn_completed_after_a_released_note_is_flushed_once(tmp_path: Path, extractor: _Extractor) -> None:
    """``A``, created in ``Z``'s second with a run id sorting before it, waited for approval past the upgrade.

    The released worker flushed ``Z`` and named it in a note; ``A`` completes after the progress converts, so the note
    does not cover it.
    """
    config = _config(tmp_path)
    worker = await _started(config)
    session = _thread("t1")
    paused = _run("A", session, T0 + 100, status=RunStatus.paused)
    _seed(config, session, [_run("Z", session, T0 + 100), paused])
    append_agent_daily_memory(
        f"[auto_flush:{session}:Z] Z's fact",
        "general",
        config,
        runtime_paths_for(config),
    )
    _save_released_entry(tmp_path, config, session, [T0 + 100, "Z"])
    assert await auto_flush.migrate_legacy_auto_flush_state(runtime_paths_for(config), config) == 1
    await worker._run_cycle()
    assert extractor.lines() == []

    paused.status = RunStatus.completed
    _seed(config, session, [paused], updated_at=T0 + 201)
    await worker._run_cycle()
    await worker._run_cycle()

    assert extractor.lines() == [_lines("A")]


@pytest.mark.asyncio
async def test_released_progress_that_never_flushed_starts_like_a_conversation_first_seen(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """An empty released marker skips the turns from before auto-flush started, as a conversation first seen does."""
    config = _config(tmp_path)
    worker = await _started(config)
    session = _thread("t1")
    _seed(config, session, [_run("old", session, T0 - 50), _run("new", session, T0 + 10)])
    _save_released_entry(tmp_path, config, session, [])
    assert await auto_flush.migrate_legacy_auto_flush_state(runtime_paths_for(config), config) == 1

    await worker._run_cycle()

    assert extractor.lines() == [_lines("new")]
    assert _entry(tmp_path, session)["seq"] == 2


@pytest.mark.asyncio
async def test_delegated_task_sessions_are_not_flushed(tmp_path: Path, extractor: _Extractor) -> None:
    """A task another agent delegated is the delegating agent's conversation, not the delegate's."""
    config = _config(tmp_path)
    worker = await _started(config)
    delegated = "delegate:other:general:abc"
    _seed(config, delegated, [_run("task", f"{ROOM}:$x", T0 + 10)])

    await worker._run_cycle()

    assert extractor.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["active", "removed"])
async def test_conversations_in_a_contact_room_are_not_flushed(
    tmp_path: Path,
    extractor: _Extractor,
    status: ContactStatus,
) -> None:
    """The other side of a contact drove the conversations in its room, even once the contact is removed."""
    data = _with_template()
    data["personal_agents"]["mind"]["agent"]["contacts"] = {}
    data["memory"] = {"backend": "file", "auto_flush": {"enabled": True, "idle_seconds": 1}}
    config = bind_runtime_paths(
        _load(tmp_path, data, entries=[_personal(), _personal(CO_OWNER)]),
        test_runtime_paths(tmp_path),
    )
    contact_room = "!contact:example.org"
    record = ContactRecord(
        id="c1",
        status=status,
        requester=ContactParty(kind="agent", id="mind_alice", owner=OWNER),
        target=ContactParty(kind="agent", id="mind_bob", owner=CO_OWNER),
        reason="Plan the dinner",
        requester_side=ContactSide(),
        target_side=ContactSide(),
        origin_room_id=ROOM,
        origin_thread_id=None,
        room_id=contact_room,
    )
    update_contacts(runtime_paths_for(config), lambda book: book.contacts.append(record))
    worker = await _started(config)
    contact_thread, ordinary = _thread("talk", contact_room), _thread("t1")
    _seed(config, contact_thread, [_run("thread", contact_thread, T0 + 10)], agent="mind_bob")
    _seed(config, contact_room, [_run("room", contact_room, T0 + 20)], agent="mind_bob")
    _seed(config, ordinary, [_run("ordinary", ordinary, T0 + 30)], agent="mind_bob")

    await worker._run_cycle()

    assert extractor.lines() == [_lines("ordinary")]


@pytest.mark.asyncio
async def test_a_conversation_still_active_is_not_read_and_reads_happen_off_the_event_loop(
    tmp_path: Path,
    extractor: _Extractor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only conversations quiet for ``idle_seconds`` are decoded, and decoding never blocks the event loop."""
    config, clock = _config(tmp_path, idle_seconds=120), _Clock()
    worker = await _started(config, clock)
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0 + 900)], updated_at=T0 + 990)
    loop_thread = threading.get_ident()
    reads: list[bool] = []
    real_read_conversation = session_runs._read_conversation

    def read_conversation(
        storage: ConversationStore,
        session_id: str,
        *,
        agent_name: str,
        updated_at: int,
    ) -> DueConversation:
        reads.append(threading.get_ident() != loop_thread)
        return real_read_conversation(storage, session_id, agent_name=agent_name, updated_at=updated_at)

    monkeypatch.setattr(session_runs, "_read_conversation", read_conversation)

    await worker._run_cycle()
    assert (reads, extractor.calls) == ([], [])

    with patch.object(auto_flush, "create_session_storage", wraps=create_session_storage) as open_store:
        await worker._run_cycle()
    open_store.assert_not_called()
    clock.now = T0 + 990 + 120
    await worker._run_cycle()
    assert reads == [True]
    assert extractor.lines() == [_lines("r1")]


@pytest.mark.asyncio
async def test_a_zero_idle_time_still_waits_a_second(tmp_path: Path, extractor: _Extractor) -> None:
    """A turn stored in the same second as a pass could share the update time the pass recorded, so it waits."""
    config, clock = _config(tmp_path, idle_seconds=0), _Clock()
    worker = await _started(config, clock)
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0 + 10)], updated_at=int(clock.now))

    await worker._run_cycle()
    assert extractor.calls == []

    clock.now += 1
    await worker._run_cycle()
    assert extractor.lines() == [_lines("r1")]


@pytest.mark.asyncio
async def test_a_long_backlog_is_flushed_oldest_first_over_passes(tmp_path: Path, extractor: _Extractor) -> None:
    """Each pass extracts the oldest new turns that fit, so a backlog bigger than one extraction loses nothing."""
    config = _config(tmp_path, extractor={"max_messages_per_flush": 4})
    worker = await _started(config)
    session = _thread("t1")
    _seed(config, session, [_run(f"r{index}", session, T0 + index) for index in range(1, 6)])

    for _ in range(4):
        await worker._run_cycle()

    assert extractor.lines() == [_lines("r1", "r2"), _lines("r3", "r4"), _lines("r5")]
    assert len(_general_notes(tmp_path)) == 3


def test_a_turn_too_long_for_one_extraction_keeps_its_newest_lines(tmp_path: Path) -> None:
    """A single turn over the limits is sent alone with its newest lines, after any turns with nothing said."""
    settings = _config(tmp_path, extractor={"max_messages_per_flush": 2}).memory.auto_flush
    session = _thread("t1")
    automation = _run("auto", session, T0 + 5, hook_source="automation/dreaming")
    messages = [Message(role="user", content=f"part {index}") for index in range(4)]
    long_turn, following = _run("long", session, T0 + 10, messages=messages), _run("next", session, T0 + 20)

    turns = [LoggedRun(seq, run) for seq, run in enumerate([automation, long_turn, following], 1)]

    assert auto_flush._next_batch(turns, settings) == (turns[:2], [f"{ALICE}: part 2", f"{ALICE}: part 3"])


def test_each_turn_is_read_as_who_said_what() -> None:
    """Each line names its sender; system and tool messages and blank text are left out."""
    coalesced = "<messages>" + render_msg_tag(sender=BOB, body="Bob owns Atlas.") + "</messages>"
    messages = [
        Message(role="system", content="system prompt"),
        Message(role="user", content=coalesced),
        Message(role="user", content="question   with\n spaces"),
        Message(role="tool", content="tool output"),
        Message(role="assistant", content="x" * 600),
        Message(role="assistant", content="   "),
    ]

    lines = auto_flush._run_lines(_run("r1", _thread("t1"), T0 + 10, messages=messages))

    assert lines == [f"{BOB}: Bob owns Atlas.", f"{ALICE}: question with spaces", f"assistant: {'x' * 497}..."]


def test_the_character_limit_bounds_each_extraction(tmp_path: Path) -> None:
    """``max_chars_per_flush`` ends a batch, and a single turn over it keeps only its newest lines."""
    settings = _config(tmp_path, extractor={"max_chars_per_flush": 30}).memory.auto_flush
    session = _thread("t1")
    turns = [LoggedRun(1, _run("r1", session, T0 + 10)), LoggedRun(2, _run("r2", session, T0 + 20))]

    assert auto_flush._next_batch(turns, settings) == (turns[:1], ["assistant: answer r1"])


@pytest.mark.asyncio
async def test_failures_back_off_from_when_they_happen_and_are_given_up_after_the_stale_ttl(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """The cooldown doubles from each failure's end, and turns failing for ``stale_ttl_seconds`` are given up."""
    config, clock = _config(tmp_path, stale_ttl_seconds=3600), _Clock()
    worker = await _started(config, clock)
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0 + 10)])
    extractor.error, extractor.clock, extractor.takes = OSError("model unavailable"), clock, 5
    cooldown = config.memory.auto_flush.retry_cooldown_seconds

    await worker._run_cycle()
    entry = _entry(tmp_path, session)
    assert (entry["failures"], entry["failing_since"], entry["retry_at"]) == (1, T0 + 1005, T0 + 1005 + cooldown)

    clock.now = T0 + 1005 + cooldown - 1
    with patch.object(auto_flush, "create_session_storage", wraps=create_session_storage) as open_store:
        await worker._run_cycle()
    open_store.assert_not_called()
    assert len(extractor.calls) == 1

    clock.now = T0 + 1005 + cooldown
    await worker._run_cycle()
    entry = _entry(tmp_path, session)
    assert (entry["failures"], entry["retry_at"]) == (2, clock.now + 2 * cooldown)

    clock.now = T0 + 1005 + 3600 - 5
    await worker._run_cycle()
    entry = _entry(tmp_path, session)
    assert (entry["failures"], entry["seq"]) == (0, 1)
    assert _general_notes(tmp_path) == []

    clock.now += 10_000
    await worker._run_cycle()
    assert len(extractor.calls) == 3


@pytest.mark.asyncio
async def test_giving_up_moves_past_the_failing_turns_not_ones_already_written(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """A give-up skips the batch that kept failing, not the turns an unrecorded note already covers."""
    config = _config(tmp_path, stale_ttl_seconds=3600, extractor={"max_messages_per_flush": 2})
    clock = _Clock()
    worker = await _started(config, clock)
    session = _thread("t1")
    _seed(config, session, [_run(f"r{index}", session, T0 + 10 + index) for index in range(1, 4)])
    append_agent_daily_memory(
        f"[auto_flush:{session}@1] written before its progress was saved",
        "general",
        config,
        runtime_paths_for(config),
    )
    extractor.error = OSError("model unavailable")

    await worker._run_cycle()
    clock.now += 3600
    await worker._run_cycle()

    assert extractor.lines() == [_lines("r2"), _lines("r2")]
    assert _entry(tmp_path, session)["seq"] == 2
    extractor.error = None
    await worker._run_cycle()
    assert extractor.lines()[-1] == _lines("r3")


@pytest.mark.asyncio
async def test_a_timed_out_extraction_backs_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An extraction over ``max_extraction_seconds`` is abandoned and retried after the cooldown."""
    config = _config(tmp_path, extractor={"max_extraction_seconds": 1})
    worker = await _started(config)
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0 + 10)])

    async def slow(**_: object) -> str:
        await asyncio.sleep(5)
        return "too late"

    monkeypatch.setattr(auto_flush, "_extract_memory_summary", slow)

    await worker._run_cycle()

    assert _entry(tmp_path, session)["failures"] == 1
    assert _general_notes(tmp_path) == []


@pytest.mark.asyncio
async def test_an_unreadable_conversation_backs_off_without_blocking_the_others(
    tmp_path: Path,
    extractor: _Extractor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A conversation that cannot be read backs off, gives up until it changes, and the next one is still flushed."""
    config, clock = _config(tmp_path, stale_ttl_seconds=3600), _Clock()
    worker = await _started(config, clock)
    broken, fine = _thread("broken"), _thread("fine")
    _seed(config, broken, [_run("b1", broken, T0 + 10)])
    _seed(config, fine, [_run("f1", fine, T0 + 20)])
    monkeypatch.setattr(
        session_runs,
        "_read_conversation",
        unreadable_conversations(lambda session_id: session_id == broken),
    )

    await worker._run_cycle()

    assert extractor.lines() == [_lines("f1")]
    entry = _entry(tmp_path, broken)
    cooldown = config.memory.auto_flush.retry_cooldown_seconds
    assert (entry["failures"], entry["retry_at"], entry["updated_at"]) == (1, clock.now + cooldown, 0)

    with patch.object(auto_flush, "create_session_storage", wraps=create_session_storage) as open_store:
        await worker._run_cycle()
    open_store.assert_not_called()
    clock.now += 3600
    await worker._run_cycle()
    entry = _entry(tmp_path, broken)
    assert (entry["failures"], entry["updated_at"]) == (0, T0 + 11)


@pytest.mark.asyncio
async def test_budgets_cap_each_pass_and_each_agent_and_passes_take_turns(
    tmp_path: Path,
    extractor: _Extractor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pass flushes at most its budget, at most the per-agent cap per agent, and starts with the next agent."""
    agents = {
        "general": AgentConfig(display_name="General", rooms=[]),
        "other": AgentConfig(display_name="Other", rooms=[]),
    }
    config = _config(
        tmp_path,
        agents=agents,
        batch={"max_sessions_per_cycle": 2, "max_sessions_per_agent_per_cycle": 1},
    )
    worker = await _started(config)
    for name in ("g1", "g2", "g3"):
        _seed(config, _thread(name), [_run(name, _thread(name), T0 + 10)])
    for name in ("o1", "o2"):
        _seed(config, _thread(name), [_run(name, _thread(name), T0 + 10)], agent="other")

    await worker._run_cycle()
    first = {call["agent_name"] for call in extractor.calls}
    assert first == {"general", "other"}
    assert len(extractor.calls) == 2

    config.memory.auto_flush.batch.max_sessions_per_cycle = 1
    config.memory.auto_flush.batch.max_sessions_per_agent_per_cycle = 3
    _publish_worker_config(worker, config)
    listed: list[str] = []
    real_updated_sessions = session_runs.updated_sessions

    def updated_sessions(storage: ConversationStore, *, since: int) -> list[tuple[str, int]]:
        listed.append(storage.names.storage_name)
        return real_updated_sessions(storage, since=since)

    monkeypatch.setattr(session_runs, "updated_sessions", updated_sessions)
    await worker._run_cycle()
    await worker._run_cycle()
    assert [call["agent_name"] for call in extractor.calls[2:]] == ["general", "other"]
    # Once a pass has spent its budget, the agents after it are not even listed.
    assert listed == ["general", "other"]


@pytest.mark.asyncio
@pytest.mark.parametrize("in_place", [False, True], ids=["new-config", "in-place-sync"])
async def test_a_policy_reload_leaves_the_flush_pass_due(
    tmp_path: Path,
    extractor: _Extractor,
    monkeypatch: pytest.MonkeyPatch,
    in_place: bool,
) -> None:
    """A reload leaves both the in-flight and unattempted turns due until a later permitted pass."""
    config = _config(tmp_path, batch={"max_sessions_per_agent_per_cycle": 2, "max_sessions_per_cycle": 2})
    worker = await _started(config)
    first, second = _thread("first"), _thread("second")
    _seed(config, first, [_run("r1", first, T0 + 10)])
    _seed(config, second, [_run("r2", second, T0 + 20)])

    async def extract_and_reload(**kwargs: object) -> str | None:
        if not extractor.calls:
            denial = AIPolicyConfig(default="any", purposes={"memory": []})
            if in_place:
                config.ai_policy = denial
                _publish_worker_config(worker, config)
            else:
                _publish_worker_config(worker, config.model_copy(update={"ai_policy": denial}))
        return await extractor(**kwargs)

    monkeypatch.setattr(auto_flush, "_extract_memory_summary", extract_and_reload)
    await worker._run_cycle()

    assert extractor.lines() == [_lines("r1")]
    for session in (first, second):
        with pytest.raises(StopIteration):
            _entry(tmp_path, session)

    if in_place:
        config.ai_policy = None
    _publish_worker_config(worker, config)
    await worker._run_cycle()
    assert extractor.lines() == [_lines("r1"), _lines("r1"), _lines("r2")]


@pytest.mark.asyncio
@pytest.mark.parametrize("opt_out", [False, True], ids=["inherits", "opted-out"])
async def test_a_logging_reload_during_extraction_protects_the_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    opt_out: bool,
) -> None:
    """The active extraction keeps its policy but its failure logs use the new plan."""
    config = _config(tmp_path)
    worker = await _started(config)
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0 + 10)])

    async def extract_and_fail(**_kwargs: object) -> None:
        live = config.model_copy(deep=True)
        live.agents["general"].log_llm_requests = False if opt_out else None
        _publish_worker_config(worker, live)
        msg = "invented extraction detail"
        raise RuntimeError(msg)

    monkeypatch.setattr(auto_flush, "_extract_memory_summary", extract_and_fail)
    with capture_logs() as logs:
        await worker._run_cycle()

    [entry] = [log for log in logs if log["event"] == "Memory auto-flush failed"]
    assert bool(entry.get("exc_info")) is not opt_out
    assert _entry(tmp_path, session)["failures"] == 1
    assert _general_notes(tmp_path) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_zone", [False, True], ids=["global-policy", "agent-zone"])
async def test_a_standing_memory_policy_denial_leaves_turns_pending(
    tmp_path: Path,
    agent_zone: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A policy denial does not enter failure backoff or discard turns after the stale TTL."""
    config, clock = _config(tmp_path, stale_ttl_seconds=3600), _Clock()
    worker = await _started(config, clock)
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0 + 10)])
    if agent_zone:
        config.agents["general"].allow_ai_tags = []
    else:
        config.ai_policy = AIPolicyConfig(default="any", purposes={"memory": []})
    _publish_worker_config(worker, config)
    failure = Mock(wraps=auto_flush._record_failure)
    monkeypatch.setattr(auto_flush, "_record_failure", failure)

    await worker._run_cycle()
    clock.now += 3601
    with patch.object(auto_flush, "create_session_storage", wraps=create_session_storage) as open_store:
        await worker._run_cycle()
    open_store.assert_called_once()

    failure.assert_not_called()
    assert _general_notes(tmp_path) == []
    config.ai_policy = None
    config.agents["general"].allow_ai_tags = None
    _publish_worker_config(worker, config)
    extract = _Extractor()
    monkeypatch.setattr(auto_flush, "_extract_memory_summary", extract)
    await worker._run_cycle()
    assert extract.lines() == [_lines("r1")]
    assert _entry(tmp_path, session)["seq"] == 1


@pytest.mark.asyncio
async def test_no_reply_moves_on_without_extracting_the_same_turns_again(tmp_path: Path, extractor: _Extractor) -> None:
    """When the model finds nothing durable, nothing is written and only later turns are read next time."""
    config = _config(tmp_path)
    worker = await _started(config)
    session = _thread("t1")
    first = _run("r1", session, T0 + 10)
    _seed(config, session, [first])
    extractor.summary = None

    await worker._run_cycle()
    await worker._run_cycle()
    assert extractor.lines() == [_lines("r1")]
    assert _general_notes(tmp_path) == []

    _seed(config, session, [first, _run("r2", session, T0 + 20)])
    await worker._run_cycle()
    assert extractor.lines() == [_lines("r1"), _lines("r2")]


@pytest.mark.asyncio
async def test_cancelling_the_worker_mid_extraction_loses_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown cancels the worker; the conversation it was flushing is flushed by the next start."""
    config, clock = _config(tmp_path), _Clock()
    first_extractor = _Extractor()
    monkeypatch.setattr(auto_flush, "_extract_memory_summary", first_extractor)
    worker = await _started(config, clock)
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0 + 10)])
    entered = asyncio.Event()

    async def hangs(**_: object) -> str:
        entered.set()
        await asyncio.Event().wait()
        return "never"

    monkeypatch.setattr(auto_flush, "_extract_memory_summary", hangs)
    task = asyncio.create_task(worker.run())
    await asyncio.wait_for(entered.wait(), timeout=10)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert _general_notes(tmp_path) == []

    monkeypatch.setattr(auto_flush, "_extract_memory_summary", first_extractor)
    await _worker(config, clock)._run_cycle()
    assert first_extractor.lines() == [_lines("r1")]
    assert len(_general_notes(tmp_path)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("level", "operation"),
    [("namespace", "lstat"), ("instance", "lstat"), ("instance", "iterdir"), ("agent", "lstat")],
)
async def test_private_discovery_retries_directory_errors(
    tmp_path: Path,
    extractor: _Extractor,
    level: str,
    operation: str,
) -> None:
    """A restart catches up shared scopes and retries private directories that could not be checked."""
    config, clock = _private_config(tmp_path), _Clock()
    config.agents["general"] = AgentConfig(display_name="General", rooms=[])
    (await _started(config, clock))._unsubscribe()
    shared, private, healthy = _thread("shared"), _thread("private"), _thread("healthy")
    alice, bob = _requester(config, ALICE), _requester(config, BOB)
    # These writes precede the new worker's subscription, so discovery must find them.
    _seed(config, shared, [_run("r1", shared, T0 + 10)])
    _seed(config, private, [_run("r2", private, T0 + 10)], agent="mind", identity=alice)
    _seed(config, healthy, [_run("r3", healthy, T0 + 10)], agent="mind", identity=bob)
    worker = _worker(config, clock)
    worker_key = resolve_worker_key("user", alice, agent_name="mind")
    assert worker_key is not None
    scope_root = private_instance_scope_root_path(tmp_path / "agent_state", worker_key)
    unreadable = {"namespace": scope_root.parent, "instance": scope_root, "agent": scope_root / "mind"}[level]

    healthy_instances = [] if level == "namespace" else [("mind", BOB)]
    with patch.object(auto_flush, "create_session_storage", wraps=create_session_storage) as open_store:
        with _deny_path_operation(unreadable, operation, "private directory could not be checked"):
            # Best-effort callers such as automations must also keep the healthy requester.
            assert requester_identity.agent_instances(config, runtime_paths_for(config), ["mind"]) == healthy_instances
            await worker._run_cycle()
            await worker._run_cycle()
        before = [_lines("r1")] if level == "namespace" else [_lines("r3"), _lines("r1")]
        assert extractor.lines() == before
        assert open_store.call_count == len(before)
        open_store.reset_mock()

        await worker._run_cycle()
        await worker._run_cycle()

    after = [_lines("r2"), _lines("r3")] if level == "namespace" else [_lines("r2")]
    assert extractor.lines() == before + after
    assert open_store.call_count == len(after)


@pytest.mark.asyncio
async def test_an_unreadable_progress_file_starts_over_without_flushing_history(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """A corrupt progress file starts again from the current pass, so no earlier conversation is flushed."""
    config, clock = _config(tmp_path), _Clock()
    worker = await _started(config, clock)
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0 + 10)])
    (tmp_path / "tracking" / "memory_auto_flush.json").write_text("{", encoding="utf-8")

    await worker._run_cycle()

    assert extractor.calls == []
    state = json.loads((tmp_path / "tracking" / "memory_auto_flush.json").read_text(encoding="utf-8"))
    assert state["started_at"] == clock.now


@pytest.mark.asyncio
async def test_only_agents_whose_effective_backend_is_file_are_flushed(tmp_path: Path, extractor: _Extractor) -> None:
    """A per-agent file backend is flushed under a global Mem0 default, and a per-agent Mem0 override is not."""
    agents = {
        "general": AgentConfig(display_name="General", rooms=[], memory_backend="file"),
        "other": AgentConfig(display_name="Other", rooms=[], memory_backend="mem0"),
    }
    config = _config(tmp_path, agents=agents)
    config.memory.backend = "mem0"
    worker = await _started(config)
    _seed(config, _thread("g"), [_run("g1", _thread("g"), T0 + 10)])
    _seed(config, _thread("o"), [_run("o1", _thread("o"), T0 + 10)], agent="other")

    await worker._run_cycle()

    assert [call["agent_name"] for call in extractor.calls] == ["general"]
    with pytest.raises(StopIteration):
        _entry(tmp_path, _thread("o"))


@pytest.mark.asyncio
async def test_a_shared_agent_note_lands_in_its_canonical_workspace(tmp_path: Path, extractor: _Extractor) -> None:
    """A shared agent's notes go to its workspace's daily file whatever its worker scope."""
    config = _config(tmp_path)
    config.agents["general"].worker_scope = "user"
    worker = await _started(config)
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0 + 10)])

    await worker._run_cycle()

    assert [call["execution_identity"] for call in extractor.calls] == [None]
    assert len(_general_notes(tmp_path)) == 1


@pytest.mark.asyncio
async def test_a_note_warms_the_semantic_index(
    tmp_path: Path,
    extractor: _Extractor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A written note schedules a background refresh of the agent's semantic file-memory index."""
    config = _config(tmp_path)
    config.memory.search.mode = "semantic"
    scheduler = refresh_scheduler.KnowledgeRefreshScheduler()
    refresh = AsyncMock()
    monkeypatch.setattr(refresh_scheduler, "_runtime_scheduler", scheduler)
    monkeypatch.setattr(refresh_scheduler.KnowledgeRefreshScheduler, "_run_refresh", refresh)
    worker = await _started(config)
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0 + 10)])

    await worker._run_cycle()

    refresh.assert_awaited_once()
    assert refresh.await_args is not None
    target, scheduled = refresh.await_args.args
    workspace = agent_workspace_root_path(tmp_path, "general")
    assert scheduled.config.knowledge_bases[target.base_id].path == str(workspace.resolve())
    assert extractor.calls


@pytest.mark.asyncio
async def test_existing_memories_reach_the_extractor(tmp_path: Path, extractor: _Extractor) -> None:
    """The extractor sees the agent's canonical memories, from MEMORY.md and daily notes, to avoid repeating them."""
    config = _config(tmp_path)
    config.agents["general"].worker_scope = "user"
    config.memory.auto_flush.extractor.include_memory_context.snippet_max_chars = 200
    alice = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id=ALICE,
        room_id=ROOM,
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-alice",
    )
    with detached_tool_scope(alice):
        added = await add_agent_memory("Alice-authored shared memory", "general", config, runtime_paths_for(config))
        assert added is not None
        assert added.status == "created"
    append_agent_daily_memory("Shared daily memory", "general", config, runtime_paths_for(config))
    worker = await _started(config)
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0 + 10)])

    await worker._run_cycle()

    [call] = extractor.calls
    context = cast("str", call["existing_context"])
    assert "Alice-authored shared memory" in context
    assert "Shared daily memory" in context


@pytest.mark.asyncio
async def test_each_cycle_lazily_reuses_memories_per_scope_and_appends_off_loop(
    tmp_path: Path,
    extractor: _Extractor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each private instance reads once when needed, sees its own new notes, and reloads on the next pass."""
    config = _private_config(tmp_path)
    alice, bob = _requester(config, ALICE), _requester(config, BOB)
    load = AsyncMock(wraps=list_all_agent_memories)
    monkeypatch.setattr(auto_flush, "list_all_agent_memories", load)
    append_threads: list[int] = []

    def append_note(
        content: str,
        agent_name: str,
        config: Config,
        runtime_paths: RuntimePaths,
        execution_identity: ToolExecutionIdentity | None = None,
    ) -> MemoryResult:
        append_threads.append(threading.get_ident())
        return append_agent_daily_memory(content, agent_name, config, runtime_paths, execution_identity)

    monkeypatch.setattr(auto_flush, "append_agent_daily_memory", append_note)
    worker = await _started(config)
    old = _thread("old")
    _seed(config, old, [_run("old", old, T0 - 10)], agent="mind", identity=alice, updated_at=T0 + 5)
    await worker._run_cycle()
    load.assert_not_awaited()

    for index, (name, identity) in enumerate((("a1", alice), ("a2", alice), ("b1", bob)), start=1):
        session = _thread(name)
        _seed(config, session, [_run(name, session, T0 + 10 + index)], agent="mind", identity=identity)
    await worker._run_cycle()

    assert sorted(call.kwargs["execution_identity"].requester_id for call in load.await_args_list) == [ALICE, BOB]
    contexts = {call["session_id"]: cast("str", call["existing_context"]) for call in extractor.calls}
    assert contexts[_thread("a1")] == contexts[_thread("b1")] == ""
    first_seq = _entry(tmp_path, _thread("a1"))["seq"]
    assert f"[auto_flush:{_thread('a1')}@{first_seq}] important decision" in contexts[_thread("a2")]
    assert len(append_threads) == 3
    assert threading.get_ident() not in append_threads

    append_agent_daily_memory("Externally added note", "mind", config, runtime_paths_for(config), alice)
    session = _thread("a3")
    _seed(config, session, [_run("a3", session, T0 + 20)], agent="mind", identity=alice)
    await worker._run_cycle()

    assert load.await_count == 3
    assert "Externally added note" in cast("str", extractor.calls[-1]["existing_context"])


@pytest.mark.asyncio
@pytest.mark.parametrize("later_file", [False, True], ids=["unstructured-tail", "later-structured-file"])
async def test_new_note_reaches_same_cycle_context_in_file_order(
    tmp_path: Path,
    extractor: _Extractor,
    later_file: bool,
) -> None:
    """The next extraction sees today's new note at the default 40-result context cutoff."""
    config = _config(tmp_path)
    append_agent_daily_memory("Earlier note from today", "general", config, runtime_paths_for(config))
    daily = agent_workspace_root_path(tmp_path, "general") / "memory"
    (daily / "2000-01-01.md").write_text(
        "Handwritten note\n" + "".join(f"- [id=entry-{i}] Stored entry {i}\n" for i in range(38)),
        encoding="utf-8",
    )
    if later_file:
        (daily / "9999-12-31.md").write_text("- [id=later] Note from a later file\n", encoding="utf-8")
    extractor.summary = "important   decision"
    worker = await _started(config)
    first, second = _thread("first"), _thread("second")
    _seed(config, first, [_run("r1", first, T0 + 10)])
    _seed(config, second, [_run("r2", second, T0 + 11)])

    await worker._run_cycle()

    first_call, second_call = extractor.calls
    assert (first_call["session_id"], second_call["session_id"]) == (first, second)
    first_seq = _entry(tmp_path, first)["seq"]
    assert cast("str", second_call["existing_context"]).splitlines() == [
        "- Stored entry 35",
        "- Stored entry 36",
        "- Stored entry 37",
        "- Earlier note from today",
        f"- [auto_flush:{first}@{first_seq}] important decision",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("hook_source", [None, "github_pr:watch"], ids=["direct-trigger", "polled-pr"])
async def test_draft_runs_never_reach_a_search_enabled_memory_extractor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hook_source: str | None,
) -> None:
    """A discarded draft still advances the flush cursor; ordinary turns still reach the configured extractor."""
    config = _config(tmp_path)
    model = {
        "provider": "google",
        "id": "gemini-3.1-pro-preview",
        "api_key": "test-key",
        "extra_kwargs": {"search": True},
    }
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return gemini_sse(
            {
                "candidates": [
                    {
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "NO_REPLY"}]},
                        "finishReason": "STOP",
                    },
                ],
            },
        )

    install_model_providers(monkeypatch, {"default": build_gemini_adapter(model, tmp_path, respond)})
    worker = await _started(config)
    session = _thread("t1")
    draft = _run("draft", session, T0 + 10, hook_source=hook_source)
    draft.metadata = {**(draft.metadata or {}), TURN_RESTRICTIONS_KEY: {"denied": [], "no_tools": True}}
    _seed(config, session, [draft])
    await worker._run_cycle()
    assert not requests

    _seed(config, session, [draft, _run("human", session, T0 + 20)])
    await worker._run_cycle()
    [request] = requests
    assert "googleSearch" in json.dumps(request["tools"])
    prompt = json.dumps(request["contents"])
    assert "question human" in prompt
    assert "question draft" not in prompt
    assert "answer draft" not in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(("extractor_model", "used_model"), [(None, "default"), ("fast", "fast")])
async def test_extraction_runs_on_the_extractor_model_when_one_is_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extractor_model: str | None,
    used_model: str,
) -> None:
    """An agent on a slow model can leave extraction to a faster one, and otherwise extracts with its own."""
    config = _config(tmp_path)
    config.memory.auto_flush.extractor.model = extractor_model
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0 + 10)])
    requested: list[str] = []
    model = ScriptedModel([answer("NO_REPLY")])

    def model_provider(_config: object, _runtime_paths: object, model_name: str, **_kwargs: object) -> ScriptedModel:
        requested.append(model_name)
        return model

    monkeypatch.setattr("mindroom.providers.registry.build_model_provider", model_provider)

    await auto_flush._extract_memory_summary(
        config=config,
        runtime_paths=runtime_paths_for(config),
        agent_name="general",
        session_id=session,
        lines=_lines("r1"),
        existing_context="",
        execution_identity=None,
    )

    assert requested == [used_model]
    assert not model.requests[0].overrides.prompt_cache


@pytest.mark.asyncio
async def test_a_failed_extraction_run_is_a_failure_not_a_memory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider failure raises out of extraction, so the pass backs off instead of saving the error as a memory."""
    config = _config(tmp_path)
    session = _thread("t1")

    async def fail() -> None:
        message = "Error code: 401 - {'type': 'error', 'error': {'type': 'authentication_error', 'message': 'invalid x-api-key'}}"
        raise ProviderError(message, provider="Synthetic")

    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(fail)]])})
    with pytest.raises(ProviderError, match=r"^Error code: 401"):
        await auto_flush._extract_memory_summary(
            config=config,
            runtime_paths=runtime_paths_for(config),
            agent_name="general",
            session_id=session,
            lines=_lines("r1"),
            existing_context="",
            execution_identity=None,
        )


@pytest.mark.asyncio
async def test_a_refused_extraction_is_given_up_at_once_and_the_next_turns_flush(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """A safeguard refusal never changes on a retry, so the pass warns once and moves past the refused turns."""
    config = _config(tmp_path, extractor={"max_messages_per_flush": 2})
    worker = await _started(config)
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0 + 10), _run("r2", session, T0 + 11)])
    extractor.error = ModelSafeguardRefusal(provider="Synthetic", usage=MessageMetrics())

    with capture_logs() as logs:
        await worker._run_cycle()

    assert [entry["log_level"] for entry in logs] == ["warning"]
    entry = _entry(tmp_path, session)
    assert (entry["failures"], entry["retry_at"], entry["seq"]) == (0, 0, 1)
    extractor.error = None
    await worker._run_cycle()
    assert extractor.lines() == [_lines("r1"), _lines("r2")]
    assert len(_general_notes(tmp_path)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", [True, False], ids=["refusal", "stale-failure"])
async def test_increasing_the_batch_limit_during_extraction_does_not_skip_unattempted_turns(
    tmp_path: Path,
    extractor: _Extractor,
    monkeypatch: pytest.MonkeyPatch,
    refused: bool,
) -> None:
    """Giving up on an extraction advances only past the turns it saw, even after an in-place reload."""
    config = _config(tmp_path, stale_ttl_seconds=3600, extractor={"max_messages_per_flush": 2})
    clock = _Clock()
    worker = await _started(config, clock)
    session = _thread("t1")
    _seed(config, session, [_run("r1", session, T0 + 10), _run("r2", session, T0 + 11)])
    if refused:
        extractor.error = ModelSafeguardRefusal(provider="Synthetic", usage=MessageMetrics())
    else:
        extractor.error = OSError("model unavailable")
        await worker._run_cycle()
        assert _entry(tmp_path, session)["failures"] == 1
        clock.now += 3600

    async def extract_and_reload(**kwargs: object) -> str | None:
        config.memory.auto_flush.extractor.max_messages_per_flush = 4
        _publish_worker_config(worker, config)
        return await extractor(**kwargs)

    with monkeypatch.context() as patch_extractor:
        patch_extractor.setattr(auto_flush, "_extract_memory_summary", extract_and_reload)
        await worker._run_cycle()

    assert extractor.lines() == [_lines("r1")] * (1 if refused else 2)
    assert _entry(tmp_path, session)["seq"] == 1
    extractor.error = None
    await worker._run_cycle()
    assert extractor.lines()[-1] == _lines("r2")
    assert len(_general_notes(tmp_path)) == 1


def test_credentials_are_removed_before_the_extractor() -> None:
    """A token pasted into a conversation stays out of the extraction prompt and so out of daily memory."""
    token = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    content = f"the deploy token is {token}\npassword: hunter2\nremember the deploy is Friday"

    text = "\n".join(
        auto_flush._run_lines(_run("r1", _thread("t1"), T0 + 10, messages=[Message(role="user", content=content)])),
    )

    assert token not in text
    assert "hunter2" not in text
    # A secret on one line does not swallow the lines after it.
    assert "remember the deploy is Friday" in text


def test_context_that_hooks_attach_to_a_message_stays_out_of_the_extractor() -> None:
    """A location a hook added to the prompt is MindRoom's, so it never reaches daily memory."""
    block = render_enrichment_block([EnrichmentItem(key="location", text="latitude: 47.6")])
    messages = [
        Message(role="user", content=render_msg_tag(sender=ALICE, body=f"When does Atlas ship?\n\n{block}")),
        Message(role="user", content=render_msg_tag(sender=ALICE, body=block)),
    ]

    lines = auto_flush._run_lines(_run("r1", _thread("t1"), T0 + 10, messages=messages))

    assert lines == [f"{ALICE}: When does Atlas ship?"]


def test_extractor_output_becomes_one_line_of_distinct_facts() -> None:
    """List markers and repeats are dropped, and an answer of only the no-reply token means nothing to note."""
    raw = "\n- Atlas ships Friday.\n* atlas ships friday.\n2. Priya owns QA.\nNO_REPLY\n\n"

    assert auto_flush._sanitize_extractor_output(raw, "NO_REPLY") == "Atlas ships Friday. | Priya owns QA."
    assert auto_flush._sanitize_extractor_output("  no_reply \n", "NO_REPLY") is None


@pytest.mark.asyncio
async def test_service_runs_one_worker_while_auto_flush_is_enabled(tmp_path: Path) -> None:
    """Enabling starts one worker that reads redactions through the service; disabling cancels its pass at once."""
    config = _config(tmp_path)
    service = MemoryAutoFlushService(
        runtime_paths=runtime_paths_for(config),
        config_provider=lambda: config,
        redacted_event_ids=_no_redactions,
    )
    started = asyncio.Event()
    workers: list[_MemoryAutoFlushWorker] = []

    async def pass_that_never_ends(worker: _MemoryAutoFlushWorker) -> None:
        workers.append(worker)
        started.set()
        await asyncio.Event().wait()

    with patch.object(_MemoryAutoFlushWorker, "run", pass_that_never_ends):
        await service.sync(config)
        await asyncio.wait_for(started.wait(), timeout=5)
        [worker] = workers
        worker._wake_event.clear()
        first, second = _thread("first"), _thread("second")
        _seed(config, first, [_run("r1", first, T0 + 5)])
        assert worker._pending == {("general", None): 0.0}
        assert not worker._wake_event.is_set()
        first_plan = worker.plan_provider()
        assert first_plan is not None
        assert list(first_plan.agents) == ["general"]
        config.agents["other"] = AgentConfig(display_name="Other")
        await service.sync(config)
        updated_plan = worker.plan_provider()
        assert updated_plan is not None
        assert list(updated_plan.agents) == ["general", "other"]
        assert updated_plan.config is first_plan.config
        assert worker._wake_event.is_set()
        await asyncio.wait_for(service.sync(_config(tmp_path, enabled=False)), timeout=5)

    assert workers == [worker]
    worker._pending.clear()
    _seed(config, second, [_run("r2", second, T0 + 10)])
    assert not worker._pending  # The stopped service unsubscribed while the test still owns the worker.
    assert worker.redacted_event_ids is _no_redactions
    assert not service._loop.running


@pytest.mark.asyncio
@pytest.mark.parametrize("opt_out", [False, True], ids=["inherits", "opted-out"])
async def test_disabling_auto_flush_uses_published_logging_during_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    opt_out: bool,
) -> None:
    """A simultaneous logging opt-out suppresses a pending response record, not the received usage."""
    config, clock = _config(tmp_path), _Clock()
    config.models["default"] = ModelConfig(provider="openai", id="test-model", api_key="test-key")
    config.debug.log_llm_requests = True
    live = config
    service = MemoryAutoFlushService(runtime_paths_for(config), lambda: live, _no_redactions)
    waiting = asyncio.Event()

    async def after_usage() -> None:
        waiting.set()
        await asyncio.Event().wait()

    pending = UsageReported(MessageMetrics(tokens=TokenCounts(input_tokens=12, output_tokens=3)), final=False)
    model = ScriptedModel([[pending, Await(after_usage)]])
    monkeypatch.setattr(registry, "_build_adapter", lambda *_args, **_kwargs: model)

    async def run_passes(worker: _MemoryAutoFlushWorker) -> None:
        worker.clock = clock
        await worker._run_cycle()
        session = _thread("pending-extraction")
        _seed(config, session, [_run("r1", session, T0 + 10)])
        clock.now = T0 + 1000
        await worker._run_cycle()

    with patch.object(_MemoryAutoFlushWorker, "run", run_passes), capture_logs() as logs:
        await service.sync(config)
        try:
            await asyncio.wait_for(waiting.wait(), timeout=5)
            [path] = (tmp_path / "logs" / "llm_requests").glob("*.jsonl")
            [request] = [json.loads(line) for line in path.read_text().splitlines()]
            live = config.model_copy(deep=True)
            live.memory.auto_flush.enabled = False
            if opt_out:
                live.agents["general"].log_llm_requests = False
            await asyncio.wait_for(service.sync(live), timeout=5)
        finally:
            await service.stop()

    [usage] = [entry for entry in logs if entry["event"] == "LLM usage"]
    assert usage["input_tokens"] == 12
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if opt_out:
        assert records == [request]
    else:
        _, response = records
        assert response["record"] == "response"
        assert response["request_log_id"] == request["request_log_id"]
    assert not service._loop.running


@pytest.mark.asyncio
async def test_service_discards_in_flight_private_summary_when_agent_becomes_shared(
    tmp_path: Path,
    extractor: _Extractor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An in-place reload during extraction neither writes the private summary nor consumes the turn."""
    config, clock = _private_config(tmp_path), _Clock()
    service = MemoryAutoFlushService(runtime_paths_for(config), lambda: config, _no_redactions)
    session = _thread("private")
    alice = _requester(config, ALICE)
    extracting, resume, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def run_passes(worker: _MemoryAutoFlushWorker) -> None:
        worker.clock = clock
        await worker._run_cycle()
        _seed(config, session, [_run("r1", session, T0 + 10)], agent="mind", identity=alice)
        clock.now = T0 + 1000
        await worker._run_cycle()
        finished.set()
        await asyncio.Event().wait()

    async def paused_extraction(**kwargs: object) -> str | None:
        extracting.set()
        await resume.wait()
        return await extractor(**kwargs)

    monkeypatch.setattr(auto_flush, "_extract_memory_summary", paused_extraction)
    with (
        patch.object(_MemoryAutoFlushWorker, "run", run_passes),
        patch.object(auto_flush, "append_agent_daily_memory", wraps=append_agent_daily_memory) as append,
    ):
        await service.sync(config)
        try:
            await asyncio.wait_for(extracting.wait(), timeout=5)
            config.agents["mind"].private = None
            await service.sync(config)
            resume.set()
            await asyncio.wait_for(finished.wait(), timeout=5)
        finally:
            await service.stop()

    assert extractor.lines() == [_lines("r1")]
    append.assert_not_called()
    with pytest.raises(StopIteration):
        _entry(tmp_path, session)


@pytest.mark.asyncio
async def test_service_flushes_after_config_publication_even_if_runtime_sync_fails(
    tmp_path: Path,
    extractor: _Extractor,
) -> None:
    """An unrelated reload failure after publication must not strand queued conversations."""
    config, clock = _config(tmp_path), _Clock()
    runtime_paths = runtime_paths_for(config)
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths, config=config)
    service = orchestrator._memory_auto_flush
    service.redacted_event_ids = _no_redactions
    started = asyncio.get_running_loop().create_future()

    async def capture_worker(worker: _MemoryAutoFlushWorker) -> None:
        started.set_result(worker)
        await asyncio.Event().wait()

    with (
        patch.object(_MemoryAutoFlushWorker, "run", capture_worker),
        patch(
            "mindroom.orchestration.services.reconcile_knowledge_mode_transition_states",
            side_effect=OSError("disk error"),
        ),
    ):
        await service.sync(config)
        try:
            worker = await asyncio.wait_for(started, timeout=5)
            worker.clock = clock
            await worker._run_cycle()

            reloaded = bind_runtime_paths(config.model_copy(deep=True), runtime_paths)
            reloaded.memory.auto_flush.idle_seconds = 2
            orchestrator.config = reloaded
            with pytest.raises(OSError, match="disk error"):
                await orchestrator._sync_runtime_support_services(reloaded, previous_config=config)

            clock.now = T0 + 1000
            session = _thread("post-reload")
            _seed(reloaded, session, [_run("r1", session, T0 + 10)])
            await worker._run_cycle()
            assert _entry(tmp_path, session)["seq"] == 1
            refreshed = worker.plan_provider()
            assert refreshed is not None
            assert refreshed.config is reloaded
            await worker._run_cycle()
            assert worker.plan_provider() is refreshed
        finally:
            await service.stop()

    assert extractor.lines() == [_lines("r1")]


@pytest.mark.asyncio
@pytest.mark.parametrize("checkpoint", [False, True], ids=["initial-state", "checkpoint"])
async def test_service_drains_progress_writes_on_stop(tmp_path: Path, checkpoint: bool) -> None:
    """After stop returns, a replacement worker cannot race a write from the old worker."""
    config = _config(tmp_path)
    service = MemoryAutoFlushService(runtime_paths_for(config), lambda: config, _no_redactions)
    loop = asyncio.get_running_loop()
    writing = asyncio.Event()
    release = threading.Event()
    writes = 0

    def gated_write(path: Path, payload: object) -> None:
        nonlocal writes
        writes += 1
        if writes == (2 if checkpoint else 1):
            loop.call_soon_threadsafe(writing.set)
            assert release.wait(timeout=5)
        write_json_file_durable(path, payload)

    with patch.object(auto_flush, "write_json_file_durable", gated_write):
        await service.sync(config)
        stopped = None
        try:
            await asyncio.wait_for(writing.wait(), timeout=5)
            stopped = asyncio.create_task(service.stop())
            done, _ = await asyncio.wait({stopped}, timeout=0.1)
            assert not done
        finally:
            release.set()
            if stopped is not None:
                await stopped
            else:
                await service.stop()

    state = json.loads((tmp_path / "tracking" / "memory_auto_flush.json").read_text(encoding="utf-8"))
    assert ("general" in state["agents"]) is checkpoint


@pytest.mark.asyncio
async def test_startup_migrates_flush_progress_for_all_locatable_agents(tmp_path: Path) -> None:
    """A disabled worker and removed agent still get cursors, without treating an unreadable DB as empty."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})
    agents = {name: AgentConfig(display_name=name) for name in ("general", "removed", "broken", "empty")}
    config = bind_runtime_paths(Config(agents=agents), paths)
    session = _thread("migrate")
    _seed(config, session, [_run("first", session, T0), _run("next", session, T0 + 1)], agent="removed")
    _seed(config, session, [_run("earlier", session, T0), _run("later", session, T0 + 1)])
    del config.agents["removed"]
    corrupt = tmp_path / "agent_state" / "agents" / "broken" / "sessions" / "broken.db"
    corrupt.parent.mkdir(parents=True)
    corrupt.write_bytes(b"not a database")
    legacy = {"marker": [T0, "first"], "updated_at": T0 + 10, "failures": 2, "recheck_at": 3}
    unstarted = {"updated_at": 9, "seq": None, "failures": 0, "failing_since": 0, "retry_at": 0}
    current_cursor = {"seq": 7, "recheck_at": 1}
    state = {
        "started_at": T0,
        "agents": {"general": T0 + 1},
        "scopes": {
            "agents/removed": {session: legacy},
            "agents/general": {session: {"marker": []}, "unstarted": unstarted},
            "agents/empty": {session: current_cursor},
            "agents/absent": {session: {"marker": []}},
            "agents/broken": {session: legacy},
            "private_instances/unknown/agent": {session: legacy},
        },
    }
    progress = tmp_path / "tracking" / "memory_auto_flush.json"
    progress.parent.mkdir(exist_ok=True)
    progress.write_text(json.dumps(state), encoding="utf-8")
    queues = [tmp_path / name for name in ("memory_flush_state.json", "memory_flush_state.json.tmp")]
    for path in queues:
        path.touch()

    assert await auto_flush.migrate_legacy_auto_flush_state(paths, config) == 4
    migrated = json.loads(progress.read_bytes())["scopes"]
    assert migrated["agents/removed"][session] == {
        "seq": 1,
        "updated_at": T0 + 10,
        "failures": 2,
        "retry_at": 0,
        "failing_since": 0,
    }
    assert migrated["agents/general"][session]["seq"] is None
    assert migrated["agents/general"]["unstarted"] == unstarted
    assert migrated["agents/empty"][session] == {**unstarted, "seq": 7, "updated_at": 0}
    assert migrated["agents/absent"][session]["seq"] is None
    assert migrated["agents/broken"][session] == migrated["private_instances/unknown/agent"][session] == legacy
    assert not any(path.exists() for path in queues)
    assert sorted(p.stem for p in tmp_path.rglob("*.db")) == ["broken", "general", "removed"]
    before = progress.stat().st_mtime_ns
    assert await auto_flush.migrate_legacy_auto_flush_state(paths, config) == 0
    assert progress.stat().st_mtime_ns == before


@pytest.mark.asyncio
async def test_startup_does_not_open_a_database_for_empty_flush_markers(tmp_path: Path) -> None:
    """An empty marker stays unstarted and malformed non-list markers are left alone."""
    config = _config(tmp_path)
    paths = runtime_paths_for(config)
    progress = tmp_path / "tracking" / "memory_auto_flush.json"
    progress.parent.mkdir()
    malformed = {"marker": {"when": 1}}
    state = {"scopes": {"agents/general": {"unstarted": {"marker": []}, "broken": malformed}}}
    progress.write_text(json.dumps(state), encoding="utf-8")

    blockers: list[str] = []
    with patch.object(legacy_auto_flush, "open_progress_database", side_effect=AssertionError("opened DB")):
        assert await auto_flush.migrate_legacy_auto_flush_state(paths, config, blockers=blockers) == 1
    assert not blockers

    entries = json.loads(progress.read_bytes())["scopes"]["agents/general"]
    assert entries["unstarted"] == {"updated_at": 0, "seq": None, "failures": 0, "failing_since": 0, "retry_at": 0}
    assert entries["broken"] == malformed


@pytest.mark.asyncio
async def test_startup_never_guesses_a_removed_agents_custom_session_path(tmp_path: Path) -> None:
    """An unverifiable cursor stays legacy; current data fast-paths without opening a database."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MINDROOM_SESSION_STORAGE_PATH": str(tmp_path / "external-sessions")},
    )
    progress = tmp_path / "tracking" / "memory_auto_flush.json"
    progress.parent.mkdir()
    state = {"scopes": {"agents/removed": {"old": {"marker": [1, "run"]}}}}
    progress.write_text(json.dumps(state), encoding="utf-8")
    blockers: list[str] = []
    assert await auto_flush.migrate_legacy_auto_flush_state(paths, Config(), blockers=blockers) == 0
    assert not blockers
    assert json.loads(progress.read_bytes()) == state
    assert not (tmp_path / "external-sessions").exists()
    assert [v.status for v in finalize_storage_format(paths, blockers=blockers)] == ["current", "current"]

    config = Config(agents={"general": AgentConfig(display_name="General")})
    current = {"scopes": {"agents/general": {"current": {"seq": None}}}}
    progress.write_text(json.dumps(current), encoding="utf-8")
    with patch.object(
        legacy_auto_flush,
        "configured_progress_databases",
        side_effect=AssertionError("looked up a clean scope"),
    ):
        assert await auto_flush.migrate_legacy_auto_flush_state(paths, config) == 0
    assert json.loads(progress.read_bytes()) == current
    outside = tmp_path / "outside.json"
    progress.rename(outside)
    progress.symlink_to(outside)
    assert await auto_flush.migrate_legacy_auto_flush_state(paths, config) == 0
    assert progress.is_symlink()
