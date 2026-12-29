"""Durable background readers resume the correct conversation log after a backend switch."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom.automations.exploration import check_exploration
from mindroom.automations.steps import AutomationContext
from mindroom.config.agent import AgentConfig
from mindroom.config.database import StoreDatabaseConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import tracking_dir
from mindroom.knowledge_graph.ingestion import KnowledgeGraphIngestionWorker
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.memory.auto_flush import _FlushPlan, _MemoryAutoFlushWorker
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.postgres import postgres_schema_target

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.session_storage.store import ConversationStore


def _append_turn(storage: ConversationStore, session_id: str, run_id: str, now: int) -> None:
    session = ConversationSession(session_id=session_id, kind="agent", owner_id="mind", created_at=now)
    run = RunRecord(
        run_id=run_id,
        agent_id="mind",
        session_id=session_id,
        created_at=now,
        status=RunStatus.completed,
        metadata={"room_id": "!room:example.org", "thread_id": "$thread"},
        messages=[
            Message(role="user", content=f"question {run_id}"),
            Message(role="assistant", content=f"answer {run_id}"),
        ],
        tools=[
            ToolExecution(tool_call_id=run_id, tool_name="get_issue", tool_args={"ref": run_id}, result="issue"),
        ],
    )
    assert storage.save_run(session, run, record_usage=False) == "written"


async def _assert_note_prevents_duplicate_after_unsaved_cursor(
    progress: Path,
    worker: _MemoryAutoFlushWorker,
    extractor: AsyncMock,
) -> None:
    # Simulate the PostgreSQL note append committing while its cursor did not.
    state = json.loads(progress.read_text())
    [key] = [key for key in state["scopes"] if key.startswith("postgres-")]
    del state["scopes"][key]
    progress.write_text(json.dumps(state))
    before = extractor.await_count
    await worker._run_cycle()
    assert extractor.await_count == before


@pytest.mark.asyncio
async def test_durable_readers_follow_each_ledger_across_back_and_forth_switches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    postgres_journal_url: str,
) -> None:
    """The same Matrix session and overlapping sequences must not share cursors or note tags."""
    sqlite = Config(
        agents={
            "mind": AgentConfig(
                display_name="Mind",
                knowledge_graph=True,
                automations=[{"name": "exploration", "room": "lab"}],
            ),
        },
        models={"default": ModelConfig(provider="openai", id="test")},
        memory={"backend": "file", "auto_flush": {"enabled": True, "idle_seconds": 1}},
        knowledge_graph={"model": "default", "ingest": {"idle_seconds": 1}},
    )
    target = postgres_schema_target(postgres_journal_url, prefix="consumer_progress")
    postgres = sqlite.model_copy(
        update={
            "session_storage": StoreDatabaseConfig(
                backend="postgres",
                postgres_schema=target.schema,
                database_url_env="TEST_DATABASE_URL",
            ),
        },
    )
    paths = test_runtime_paths(tmp_path)
    paths = replace(paths, process_env={**paths.process_env, "TEST_DATABASE_URL": target.database_url})
    session_id = "!room:example.org:$thread"
    now = 1_760_000_000
    monkeypatch.setattr("mindroom.automations.exploration.time", SimpleNamespace(time=lambda: now))
    monkeypatch.setattr("mindroom.session_storage.store.time", lambda: now)
    extractor = AsyncMock(return_value="important decision")
    monkeypatch.setattr("mindroom.memory.auto_flush._extract_memory_summary", extractor)
    graph = AsyncMock()

    async def redactions(_agent: str, _room: str, _ids: tuple[str, ...]) -> frozenset[str]:
        return frozenset()

    def memory_worker(config: Config) -> _MemoryAutoFlushWorker:
        plan = _FlushPlan.build(config)
        return _MemoryAutoFlushWorker(
            paths,
            redactions,
            lambda: plan,
            logging_config_provider=lambda: config,
            clock=lambda: now,
        )

    await memory_worker(sqlite)._run_cycle()

    async def consume_turn(config: Config, run_id: str, seq: int) -> None:
        nonlocal now
        now += 10
        storage = create_session_storage("mind", config, paths, None)
        _append_turn(storage, session_id, run_id, now)
        assert storage.log_end() == seq
        now += 2

        before = extractor.await_count
        worker = memory_worker(config)
        await worker._run_cycle()
        await worker._run_cycle()
        assert extractor.await_count == before + 1
        assert any(f"question {run_id}" in line for line in extractor.call_args.kwargs["lines"])

        scope = graph_scope("mind", config, paths, None)
        before = graph.add_episode.await_count
        assert await KnowledgeGraphIngestionWorker(paths, lambda: config, graph, redactions)._ingest_graph(
            config,
            scope,
            now=now,
        )
        assert not await KnowledgeGraphIngestionWorker(paths, lambda: config, graph, redactions)._ingest_graph(
            config,
            scope,
            now=now,
        )
        episodes = [call.args[1] for call in graph.add_episode.await_args_list[before:]]
        assert [(episode.kind, episode.name.rsplit(" ", 1)[-1]) for episode in episodes] == [
            ("conversation", run_id),
            ("tool_results", run_id),
        ]

        (entry,) = config.resolve_agent("mind").automations
        ctx = AutomationContext("mind", config, paths, entry, {}, {}, None, None, tmp_path, tmp_path / "exploration")
        ask = check_exploration(ctx)
        assert ask is not None
        assert ask.then is not None
        assert f'get_issue({{"ref": "{run_id}"}}): 1 times' in ask.text
        ask.then(config, "$exploration", False)
        assert check_exploration(ctx) is None

    await consume_turn(sqlite, "sqlite-first", 1)
    await consume_turn(sqlite, "sqlite-next", 2)
    await consume_turn(postgres, "postgres-first", 1)

    await _assert_note_prevents_duplicate_after_unsaved_cursor(
        tracking_dir(paths) / "memory_auto_flush.json",
        memory_worker(postgres),
        extractor,
    )

    await consume_turn(sqlite, "sqlite-resumed", 3)
    await consume_turn(postgres, "postgres-resumed", 2)
