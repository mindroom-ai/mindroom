"""Regressions for room model lock isolation across room boundaries."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import quote

import nio
import pytest

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.attachments.storage import register_local_attachment
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.custom_tools.attachments import AttachmentTools
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.custom_tools.matrix_api import MatrixApiTools, _MatrixSearchResponse
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.matrix_room import MatrixRoomTools
from mindroom.custom_tools.memory import MemoryTools
from mindroom.custom_tools.thread_summary import ThreadSummaryTools
from mindroom.custom_tools.thread_tags import ThreadTagsTools
from mindroom.knowledge_graph.episodes import RUN_DONE
from mindroom.matrix.event_types import ROOM_SETTINGS_EVENT_TYPE
from mindroom.matrix.thread_forks import CrossRoomForkDecision
from mindroom.memory import add_agent_memory, auto_flush, store_conversation_memory
from mindroom.memory._mem0_backend import Mem0MemoryBackend
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.prompt_message_tags import render_msg_tag
from mindroom.reactive_triggers import ReactiveTriggerService, TriageSpec, dispatch_reactive_trigger
from mindroom.response_turn import build_matrix_run_metadata
from mindroom.room_model_policy import (
    RoomModelPolicy,
    RoomModelPolicyViolation,
    active_lock_policy,
    room_model_policy_scope,
    strict_outbound_ai_scope,
)
from mindroom.room_settings import ALLOWED_MODELS, observe_room_settings_event
from mindroom.script_runs.models import ScriptCallState, ScriptRunState
from mindroom.thread_export import ThreadExportSource, ThreadExportTarget, export_threads_to_sources
from mindroom.thread_export.models import ThreadExportRoom
from mindroom.thread_export.storage import write_thread_payload
from mindroom.tool_system.room_policy import live_tool_room_policy
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from tests.conftest import bind_runtime_paths, runtime_paths_for
from tests.delegation_helpers import (
    _delegate_runtime_context,
    _runtime_paths,
    default_delegation_executor,
)
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.identity_helpers import entity_ids
from tests.room_settings_helpers import RoomStateHomeserver
from tests.test_automation_dreaming import _started, _workspace
from tests.test_conversation_resolver import (
    _FORK,
    _ROOM_ID,
    _SOURCE_ROOM_ID,
    _cross_room_fork_pages,
    _resolver,
    _room_aware_reader,
)
from tests.test_delegation_direct_audit import _identity
from tests.test_knowledge_graph_ingestion import (
    _answers,
    _FakeStore,
    _pass,
    _paths,
    _state,
)
from tests.test_knowledge_graph_ingestion import (
    _config as _graph_config,
)
from tests.test_knowledge_graph_ingestion import (
    _seed as _seed_graph,
)
from tests.test_knowledge_graph_ingestion import (
    _worker as _graph_worker,
)
from tests.test_listening import ROOM as LISTENING_ROOM
from tests.test_listening import T0 as LISTENING_T0
from tests.test_listening import _listening
from tests.test_matrix_api_tool import _event_response, _raw_event, _search_result
from tests.test_matrix_message_tool import _make_context
from tests.test_memory_auto_flush import (
    ROOM,
    T0,
    _Clock,
    _config,
    _entry,
    _general_notes,
    _run,
    _seed,
    _thread,
    _worker,
)
from tests.test_reactive_triggers_pipeline import (
    _ROOM_A,
    _ROOM_B,
    _bot,
    _firing,
    _room_event,
    _rule,
)
from tests.test_reactive_triggers_pipeline import (
    _config as _trigger_config,
)
from tests.test_room_model_policy import STATE, _observe
from tests.test_room_model_policy import STATE as LOCK_STATE_EVENT
from tests.test_script_tool_broker import _broker, _call_through_gateway, _request
from tests.test_skill_learning import (
    ALICE,
    _count,
    _learner,
    _runner,
    _tool_turn,
)
from tests.test_skill_learning import (
    _seed as _seed_skill_learning,
)
from tests.thread_export_helpers import thread_export_config
from tests.workflow_helpers import workflow_stack

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.event_journal import EventJournalStore
    from mindroom.history.session_runs import RoomLockReader
    from mindroom.llm.runs import RunRecord
    from tests.test_script_tool_broker import _RuntimeResolver


@pytest.mark.asyncio
async def test_thread_export_full_pass_retracts_locks_but_retains_unverified_rooms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a verified unlocked room is read; transient errors cannot prune an existing export."""
    config = thread_export_config(tmp_path)
    paths = runtime_paths_for(config)
    output = tmp_path / "exports"
    locked, uncertain, public = rooms = tuple(
        ThreadExportRoom(key=key, room_id=f"!{key}:example.test", alias="", name=key)
        for key in ("locked", "uncertain", "public")
    )
    for room in rooms:
        write_thread_payload(output, room, "$thread", {"thread": {"id": "$thread"}, "messages": []})
    observer_id = "@agent:example.test"
    client = Mock(rooms={room.room_id: nio.MatrixRoom(room.room_id, observer_id) for room in rooms})
    client.room_get_state_event = AsyncMock(
        side_effect=[
            nio.RoomGetStateEventResponse({"value": []}, *LOCK_STATE_EVENT, locked.room_id),
            nio.RoomGetStateEventError("unavailable", "M_UNKNOWN"),
            nio.RoomGetStateEventResponse({}, *LOCK_STATE_EVENT, public.room_id),
        ],
    )
    enumerate_threads = AsyncMock(return_value=([], False))
    monkeypatch.setattr("mindroom.thread_export.execution.enumerate_room_thread_root_ids", enumerate_threads)

    source = ThreadExportSource(client, Mock(), rooms, "general", AgentReplyMembershipIndex())
    (stats,) = await export_threads_to_sources(
        config=config,
        runtime_paths=paths,
        full_pass=True,
        sources=(source,),
        targets=(ThreadExportTarget(output_dir=output),),
    )

    enumerate_threads.assert_awaited_once_with(client, public.room_id, max_thread_roots=2000)
    assert stats.rooms_exported == 1
    assert not (output / locked.key).exists()
    assert (output / uncertain.key / "%24thread.yaml").is_file()


def test_dreaming_ignores_locked_and_unverified_exports_before_retraction(tmp_path: Path) -> None:
    """An existing export is only eligible after a verified unlocked state."""
    workspace = _workspace(tmp_path)
    for name in ("locked", "unverified", "public"):
        room_id = f"!{name}:example.test"
        workspace.write(f"thread_exports/{quote(room_id, safe='')}/{name}.yaml", "messages: []\n")
        if name != "unverified":
            _observe(workspace.paths, {"value": ["default"]} if name == "locked" else {}, room_id=room_id)
    _started(workspace)
    assert "/public.yaml`" in workspace.agenda()
    assert "/locked.yaml`" not in workspace.agenda()
    assert "/unverified.yaml`" not in workspace.agenda()


@pytest.mark.asyncio
async def test_skill_learning_checks_active_scope_and_rechecks_room_on_background_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither inherited locked work nor a newly locked room can start a review."""
    config, paths = _learner(tmp_path, private=True)
    _seed_skill_learning(config, paths, _tool_turn("r1"), identity=ALICE)
    homeserver = RoomStateHomeserver()
    runner = _runner(paths, homeserver.client())
    review = AsyncMock()
    monkeypatch.setattr("mindroom.skill_learning.runner.review_conversation", review)
    with room_model_policy_scope(RoomModelPolicy("!origin:example.test", ("default",))):
        assert await _count(runner, config, identity=ALICE) is None
    assert ALICE.room_id is not None
    task = await _count(runner, config, identity=ALICE)
    assert task is not None
    homeserver.events[LOCK_STATE_EVENT] = {"value": ["default"]}
    _observe(paths, homeserver.events[LOCK_STATE_EVENT], room_id=ALICE.room_id)
    await task
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_listening_redirects_under_live_lock(
    tmp_path: Path,
    journal_store: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Listening's configured background model cannot bypass the room lock."""
    listening = _listening(tmp_path, journal_store, monkeypatch, {"rooms": [LISTENING_ROOM], "model": "cheap"})
    listening.bot.client.room_get_state_event.return_value = nio.RoomGetStateEventResponse(
        {"value": ["default"]},
        *LOCK_STATE_EVENT,
        LISTENING_ROOM,
    )

    async def check_scope() -> None:
        assert active_lock_policy() == RoomModelPolicy(LISTENING_ROOM, ("default",))

    listening.turns.meanwhile = check_scope
    await listening.service._poll_once(LISTENING_T0)
    await listening.say("$heard", 10)
    with strict_outbound_ai_scope():
        await listening.service._poll_once(LISTENING_T0 + 100)
    assert listening.turns.heard() == ["$heard"]
    assert listening.turns.contexts[0].active_model_name == "default"


_MATRIX_TARGET = "!matrix-lock-target:localhost"


def _model_lock_response(room_id: str, models: list[str] | None) -> nio.RoomGetStateEventResponse:
    return nio.RoomGetStateEventResponse(
        {} if models is None else {"value": models},
        ROOM_SETTINGS_EVENT_TYPE,
        "allowed_models",
        room_id,
    )


@pytest.mark.asyncio
async def test_thread_tools_cannot_bypass_room_model_lock(tmp_path: Path) -> None:
    """Tag notes cannot be read from a stricter room or written to a broader one, nor can summaries be posted there."""
    ctx = _make_context(storage_path=tmp_path)
    ctx.client.room_get_state_event = AsyncMock(return_value=_model_lock_response(_MATRIX_TARGET, None))
    with (
        patch("mindroom.custom_tools.thread_summary.room_access_allowed", return_value=True),
        patch("mindroom.custom_tools.thread_tags.room_access_allowed", return_value=True),
        tool_runtime_context(ctx),
    ):
        with room_model_policy_scope(RoomModelPolicy(ctx.room_id, ("local",))):
            summary = await ThreadSummaryTools().set_thread_summary("private", room_id=_MATRIX_TARGET)
            tag = await ThreadTagsTools().thread_tags("tag", tag="topic", note="private", room_id=_MATRIX_TARGET)
        observe_room_settings_event(
            ctx.runtime_paths,
            _MATRIX_TARGET,
            {"type": ROOM_SETTINGS_EVENT_TYPE, "state_key": ALLOWED_MODELS.key, "content": {"value": ["default"]}},
        )
        ctx.client.room_get_state_event.return_value = _model_lock_response(_MATRIX_TARGET, ["default"])
        tags = await ThreadTagsTools().thread_tags("list", room_id=_MATRIX_TARGET)
    for response in (summary, tag, tags):
        assert "Room model lock" in json.loads(response)["message"]


@pytest.mark.parametrize(
    ("tool", "action", "kwargs", "transport"),
    [
        ("matrix_message", "read", {}, "room_messages"),
        ("matrix_message", "send", {"message": "outbound"}, "room_send"),
        ("matrix_room", "state", {}, "room_get_state"),
        ("matrix_api", "get_event", {"event_id": "$target"}, "room_get_event"),
        (
            "matrix_api",
            "put_state",
            {"event_type": "com.example.topic", "content": {"body": "outbound"}},
            "room_put_state",
        ),
    ],
)
@pytest.mark.parametrize(
    ("source", "target", "can_read", "can_send"),
    [
        (None, ["local"], False, True),
        (("local",), None, True, False),
        (("local",), ["local", "trusted"], True, False),
        (("local", "trusted"), ["local"], False, True),
        (("local",), ["local"], True, True),
        (("local",), [], False, False),
    ],
)
@pytest.mark.asyncio
async def test_matrix_tool_model_lock(
    tmp_path: Path,
    tool: str,
    action: str,
    kwargs: dict[str, object],
    transport: str,
    source: tuple[str, ...] | None,
    target: list[str] | None,
    can_read: bool,
    can_send: bool,
) -> None:
    """Authorize on refreshed Matrix state before getting data or writing content."""
    ctx = _make_context(storage_path=tmp_path, thread_id=None)
    models = {alias: ModelConfig(provider="openai", id=alias) for alias in ("local", "trusted")}
    ctx = replace(ctx, config=ctx.config.model_copy(update={"models": {**ctx.config.models, **models}}))
    client = ctx.client
    client.rooms[_MATRIX_TARGET] = nio.MatrixRoom(_MATRIX_TARGET, client.user_id)
    client.room_get_state_event = AsyncMock(return_value=_model_lock_response(_MATRIX_TARGET, target))
    client.room_messages.return_value = nio.RoomMessagesResponse(room_id=_MATRIX_TARGET, chunk=[], start="", end=None)
    client.room_send.return_value = nio.RoomSendResponse("$sent", _MATRIX_TARGET)
    client.room_get_state.return_value = nio.RoomGetStateResponse(events=[], room_id=_MATRIX_TARGET)
    client.room_get_event.return_value = _event_response(room_id=_MATRIX_TARGET)
    client.room_put_state.return_value = nio.RoomPutStateResponse("$state", _MATRIX_TARGET)
    MatrixMessageTools._recent_actions.clear()
    MatrixRoomTools._recent_actions.clear()
    MatrixApiTools._recent_write_units.clear()
    call = {
        "matrix_message": MatrixMessageTools().matrix_message,
        "matrix_room": MatrixRoomTools().matrix_room,
        "matrix_api": MatrixApiTools().matrix_api_write if action == "put_state" else MatrixApiTools().matrix_api_read,
    }[tool]
    policy = None if source is None else RoomModelPolicy(ctx.room_id, source)
    with (
        patch(f"mindroom.custom_tools.{tool}.room_access_allowed", return_value=True),
        room_model_policy_scope(policy),
        tool_runtime_context(ctx),
    ):
        result = json.loads(await call(action=action, room_id=_MATRIX_TARGET, **kwargs))
    allowed = can_send if action in {"send", "put_state"} else can_read
    assert result["status"] == ("ok" if allowed else "error"), result
    assert getattr(client, transport).await_count == int(allowed)
    client.room_get_state_event.assert_awaited_once_with(_MATRIX_TARGET, ROOM_SETTINGS_EVENT_TYPE, "allowed_models")


@pytest.mark.asyncio
async def test_locked_cross_room_fork_omits_parent(tmp_path: Path) -> None:
    """The parent lock is read from Matrix before querying any of its history."""
    ctx = _make_context(storage_path=tmp_path)
    reader = _room_aware_reader(_cross_room_fork_pages())
    models = {**ctx.config.models, "local": ModelConfig(provider="openai", id="local")}
    config = bind_runtime_paths(ctx.config.model_copy(update={"models": models}), ctx.runtime_paths)
    resolver = _resolver(config, conversation_reader=reader)
    client = resolver._client()
    client.room_get_state_event = AsyncMock(
        side_effect=lambda room_id, *_: _model_lock_response(
            room_id,
            ["local"] if room_id == _SOURCE_ROOM_ID else None,
        ),
    )
    with patch(
        "mindroom.conversation_resolver.authorize_cross_room_fork_access",
        return_value=CrossRoomForkDecision.ALLOWED,
    ) as audience_check:
        history = await resolver.fetch_thread_history(_ROOM_ID, _FORK, requester_id=ctx.requester_id)
    assert [message.event_id for message in history] == [_FORK]
    audience_check.assert_not_awaited()
    assert any(call.args[0] == _SOURCE_ROOM_ID for call in client.room_get_state_event.await_args_list)


@pytest.mark.asyncio
async def test_matrix_search_empty_room_filter_stays_scoped() -> None:
    """An empty filter must not become a search across the bot's rooms."""
    ctx = _make_context()
    ctx.client._send.return_value = _MatrixSearchResponse(
        count=1,
        next_batch=None,
        results=[_search_result(result=_raw_event(room_id=_MATRIX_TARGET))],
    )
    with tool_runtime_context(ctx):
        result = await MatrixApiTools().matrix_api_read(action="search", search_term="needle", filter={"rooms": []})
    body = json.loads(ctx.client._send.await_args.args[3])
    assert body["search_categories"]["room_events"]["filter"]["rooms"] == [ctx.room_id]
    assert json.loads(result)["status"] == "error"


@pytest.mark.asyncio
async def test_standalone_attachment_hides_newly_locked_foreign_record(tmp_path: Path) -> None:
    """An inherited attachment ID is not authority to read after its source room locks."""
    source = tmp_path / "foreign.txt"
    source.write_text("private attachment bytes", encoding="utf-8")
    record = register_local_attachment(tmp_path, source, kind="file", room_id=_MATRIX_TARGET)
    assert record is not None
    ctx = _make_context(storage_path=tmp_path, attachment_ids=(record.attachment_id,))
    ctx.client.room_get_state_event.return_value = _model_lock_response(_MATRIX_TARGET, ["default"])
    tool = AttachmentTools()
    with room_model_policy_scope(None), tool_runtime_context(ctx):
        assert json.loads(await tool.attachment(action="list"))["attachments"] == []
        denied = await tool.attachment(action="get", attachment_id=record.attachment_id, view=True)
    assert isinstance(denied, str)
    assert json.loads(denied)["status"] == "error"
    assert source.name not in denied


def _lock_reader(
    config: Config,
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    room: str,
    *contents: dict[str, object] | Exception,
) -> RoomLockReader:
    runtime = _MultiAgentOrchestrator(config=config, runtime_paths=paths)
    client = AsyncMock()
    client.rooms = {room: nio.MatrixRoom(room, "@bot:localhost")}
    client.room_get_state_event.side_effect = [
        item
        if isinstance(item, Exception)
        else nio.RoomGetStateEventResponse(item, ROOM_SETTINGS_EVENT_TYPE, ALLOWED_MODELS.key, room)
        for item in contents
    ]
    monkeypatch.setattr(
        runtime,
        "room_steward",
        lambda room_id: SimpleNamespace(client=client) if room_id == room else None,
    )
    return runtime._read_room_lock


@pytest.mark.asyncio
async def test_file_memory_lock_uses_keyword_search_and_refuses_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """File recall still works without starting the semantic index; neither tools nor turn storage add facts."""
    config = _config(tmp_path)
    config.memory.search.mode = "semantic"
    paths = runtime_paths_for(config)
    entrypoint = agent_workspace_root_path(tmp_path, "general") / "MEMORY.md"
    entrypoint.parent.mkdir(parents=True, exist_ok=True)
    entrypoint.write_text("- [id=known] violet bicycle\n", encoding="utf-8")
    semantic = AsyncMock()
    monkeypatch.setattr("mindroom.memory._file_backend.search_semantic_file_memories", semantic)
    tools = MemoryTools("general", config, paths)
    with room_model_policy_scope(RoomModelPolicy(ROOM, ("default",))):
        assert "[keyword] violet bicycle" in await tools.memory("search", query="violet")
        assert "room model lock" in await tools.memory("add", content="private")
        assert "room model lock" in await tools.memory("update", memory_id="known", content="private")
        assert "room model lock" in await tools.memory("delete", memory_id="known")
        with pytest.raises(RoomModelPolicyViolation, match="room model lock"):
            await add_agent_memory("private", "general", config, paths)
        await store_conversation_memory("private", "general", ROOM, config, paths)
    semantic.assert_not_awaited()
    assert entrypoint.read_text(encoding="utf-8") == "- [id=known] violet bicycle\n"


@pytest.mark.asyncio
async def test_mem0_room_policy_gates_before_client_creation(tmp_path: Path) -> None:
    """No Mem0 constructor without embedder opt-in; opt-in allows reads but still never writes."""
    config = _config(tmp_path)
    client = AsyncMock()
    client.search.return_value = {"results": [{"id": "stored", "memory": "violet bicycle"}]}
    create = AsyncMock(return_value=client)
    backend = Mem0MemoryBackend(runtime_paths_for(config), create)
    with room_model_policy_scope(RoomModelPolicy(ROOM, ("default",))):
        assert not (await backend.search("private", "general", config, limit=3)).results
        assert not await backend.list_all("general", config, limit=3)
        assert await backend.get("stored", "general", config) is None
        config.memory.embedder.allow_in_locked_rooms = True
        await backend.add("private", "general", config)
        await backend.update("stored", "private", "general", config)
        await backend.delete("stored", "general", config)
        await backend.store_conversation("private", "general", ROOM, config)
        create.assert_not_awaited()
        assert (await backend.search("violet", "general", config, limit=3)).results[0]["id"] == "stored"


@pytest.mark.asyncio
async def test_auto_flush_defers_unknown_then_advances_past_locked_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unavailable room is retried, and a turn skipped under the confirmed lock is never flushed on unlock."""
    config, clock, session = _config(tmp_path), _Clock(), _thread("memory-lock")
    worker = _worker(config, clock)
    worker.room_lock_reader = _lock_reader(
        config,
        runtime_paths_for(config),
        monkeypatch,
        ROOM,
        TimeoutError(),
        {"value": ["default"]},
        {},
    )

    async def extract(*, lines: list[str], **_kwargs: object) -> str:
        assert active_lock_policy() is None
        return " ".join(lines)

    monkeypatch.setattr(auto_flush, "_extract_memory_summary", extract)
    await worker._run_cycle(config)
    private = _run("private", session, T0 + 1)
    _seed(config, session, [private])
    clock.now = T0 + 10
    await worker._run_cycle(config)
    assert _entry(tmp_path, session)["seq"] is None
    clock.now = float(_entry(tmp_path, session)["retry_at"]) + 1
    await worker._run_cycle(config)
    assert _entry(tmp_path, session)["seq"] > 0
    assert not _general_notes(tmp_path)
    _seed(config, session, [private, _run("public", session, T0 + 3)])
    with strict_outbound_ai_scope():
        await worker._run_cycle(config)
    notes = "\n".join(_general_notes(tmp_path))
    assert "answer public" in notes
    assert "private" not in notes


@pytest.mark.asyncio
async def test_graph_stamps_both_episode_kinds_without_backfill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither conversation text nor tool results from a locked turn enter the graph after unlock."""
    config, paths, store = _graph_config(), _paths(tmp_path), _FakeStore()
    room, session = "!room:x", "!room:x:$graph-lock"
    worker = _graph_worker(config, paths, store)
    worker.room_lock_reader = _lock_reader(config, paths, monkeypatch, room, TimeoutError(), {"value": ["luna"]}, {})
    _seed_graph(config, paths, session, ["private"])
    await _pass(worker, config, now=T0 + 10)
    entry = _state(config, paths)["sessions"][session]
    assert not entry["markers"]
    assert not store.episodes
    now = entry["retry_at"] + 1
    await _pass(worker, config, now=now)
    assert not store.episodes
    markers = _state(config, paths)["sessions"][session]["markers"]
    assert set(markers) == {"conversation", "tool_results"}
    assert all(seq > 0 and lines == RUN_DONE for seq, lines in markers.values())
    _seed_graph(config, paths, session, ["private", "public"])
    await _pass(worker, config, now=now + 10)
    assert _answers(store) == ["Mind: answer public"]
    assert all("private" not in episode.body for _, episode, _ in store.episodes)


@pytest.mark.asyncio
async def test_unlock_before_either_background_scan_does_not_backfill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stored run carries its lock even if both scanners first see the room unlocked."""
    config, clock, store = _config(tmp_path), _Clock(), _FakeStore()
    config.agents["general"].knowledge_graph = True
    config.knowledge_graph.ingest.idle_seconds = 1
    paths, room, session = runtime_paths_for(config), "!room:x", "!room:x:$between-scans"
    memory, graph = _worker(config, clock), _graph_worker(config, paths, store)
    memory.room_lock_reader = graph.room_lock_reader = _lock_reader(config, paths, monkeypatch, room, {}, {})
    memory._load_state(T0)

    def lock_first(runs: list[RunRecord]) -> None:
        run = runs[0]
        with room_model_policy_scope(RoomModelPolicy(room, ("default",))):
            run.metadata = build_matrix_run_metadata("$event-private", [], room_id=room, extra_metadata=run.metadata)
        run.messages[0].content = render_msg_tag(sender="@alice:x", display_name="Hidden Alias", body="private text")

    _seed_graph(config, paths, session, ["private", "public"], at=T0 + 1, agent="general", edit=lock_first)
    monkeypatch.setattr(
        auto_flush,
        "_extract_memory_summary",
        AsyncMock(side_effect=lambda **kw: " ".join(kw["lines"])),
    )
    clock.now = T0 + 10
    await memory._run_cycle(config)
    assert await _pass(graph, config, now=clock.now)
    notes = "\n".join(_general_notes(tmp_path))
    assert "answer public" in notes
    assert "private" not in notes
    payloads = "\n".join(f"{episode.body} {episode.known_entities}" for _, episode, _ in store.episodes)
    assert "answer public" in payloads
    assert "Issue for public" in payloads
    assert "private" not in payloads
    assert "Hidden Alias" not in payloads


_ORIGIN = "!origin:example.test"


def _state_client(locks: dict[str, list[str]], room_id: str) -> nio.AsyncClient:
    def read(target: str, event_type: str, state_key: str) -> nio.RoomGetStateEventResponse:
        content = {"value": locks[target]} if target in locks else {}
        return nio.RoomGetStateEventResponse(content, event_type, state_key, target)

    return cast(
        "nio.AsyncClient",
        SimpleNamespace(rooms={room_id: None, _ORIGIN: None}, room_get_state_event=AsyncMock(side_effect=read)),
    )


@pytest.mark.asyncio
async def test_subagent_rejects_explicit_cloud_and_redirects_a_saved_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The old requested model cannot escape a Matrix lock applied between two turns of a saved child."""
    config = Config(
        agents={"leader": AgentConfig(display_name="Leader", delegate_to=["leader"])},
        models={name: ModelConfig(provider="openai", id=name) for name in ("default", "local")},
        defaults={"tools": []},
        memory={"backend": "none"},
    )
    paths, identity = _runtime_paths(tmp_path), _identity()
    entity_ids(config, paths)
    locks: dict[str, list[str]] = {}
    assert identity.room_id is not None
    context = replace(
        _delegate_runtime_context(config, paths, execution_identity=identity),
        client=_state_client(locks, identity.room_id),
    )
    toolkit = DelegateTools(
        "leader",
        paths,
        config,
        tmp_path,
        execution_identity=identity,
        delegation_executor=default_delegation_executor(),
    )
    built: list[str] = []

    def build(_config: Config, _paths: object, model_name: str, **_kwargs: object) -> ScriptedModel:
        built.append(model_name)
        return ScriptedModel([answer(model_name)])

    monkeypatch.setattr("mindroom.providers.registry.build_model_provider", build)
    with tool_runtime_context(context), strict_outbound_ai_scope():
        assert (await toolkit.run_subagent("Start")).startswith("default")
        [handle] = (paths.storage_root / "subagent_sessions").glob("*.json")
        saved = json.loads(handle.read_text())
        assert saved["child"]["origin_room_ids"] == [identity.room_id]
        locks[identity.room_id] = ["local"]
        assert (await toolkit.continue_subagent(saved["child"]["subagent_id"], "Continue")).startswith("local")
        assert "room model lock" in await toolkit.run_subagent("Refuse", model="default")
    assert built == ["default", "local"]


@pytest.mark.asyncio
async def test_workflow_resume_rechecks_the_saved_origin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each attempt resolves origins from the workflow record, not the room that happens to launch it."""
    locks: dict[str, list[str]] = {}
    with workflow_stack(tmp_path) as stack:
        stack.context = replace(stack.context, client=_state_client(locks, stack.context.room_id))
        original = stack.scripts.run
        observed = []

        async def run(*args: object, **kwargs: object) -> object:
            observed.append(active_lock_policy())
            return await original(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(stack.scripts, "run", run)
        try:
            with strict_outbound_ai_scope():
                intent = stack.reserve(origin_room_ids=(_ORIGIN,))
                await stack.engine.launch(intent.run_id)
                await stack.end_attempt(ScriptRunState.FAILED)
                locks[_ORIGIN] = ["default"]
                await stack.resume(intent.run_id)
            first, second = observed
            assert first is None
            assert second is not None
            assert second.room_id == _ORIGIN
            assert second.allowed_models == ("default",)
            assert _ORIGIN in stack.store.get_run(intent.run_id).origin_room_ids
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
async def test_authenticated_script_call_applies_saved_live_origin_before_ai_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI's authenticated broker grants ordinary calls but never runs a dedicated AI tool under a new lock."""
    broker, token = _broker(tmp_path, events=[])
    resolver = cast("_RuntimeResolver", broker.runtime_resolver)
    plugins = replace(resolver.context.plugins)
    registry = plugins.tools
    entries = dict(registry.entries, calculator=replace(registry.entries["calculator"], ai_service_tool=True))
    monkeypatch.setitem(vars(plugins), "tools", replace(registry, entries=entries))
    locks: dict[str, list[str]] = {}
    resolver.context = replace(
        resolver.context,
        plugins=plugins,
        client=_state_client(locks, resolver.context.room_id),
    )
    run_id = "run-2"
    broker.store.create_run(replace(broker.store.get_run("run-1"), run_id=run_id, origin_room_ids=(_ORIGIN,)))
    with strict_outbound_ai_scope():
        unlocked = await _call_through_gateway(broker, _request(run_id=run_id), token)
        # Preparation and dispatch share the confirmed reads of the owner room and saved origin.
        assert cast("AsyncMock", resolver.context.client.room_get_state_event).await_count == 2
        locks[_ORIGIN] = ["default"]
        observe_room_settings_event(
            resolver.context.runtime_paths,
            _ORIGIN,
            {"type": ROOM_SETTINGS_EVENT_TYPE, "state_key": ALLOWED_MODELS.key, "content": {"value": locks[_ORIGIN]}},
        )
        locked = await _call_through_gateway(broker, _request(run_id=run_id, call_id="call-2"), token)
    assert unlocked.state is ScriptCallState.COMPLETED
    assert locked.state is ScriptCallState.FAILED
    assert "room model lock" in str(locked.error)


@pytest.mark.asyncio
async def test_detached_room_origin_requires_a_recent_observation(tmp_path: Path) -> None:
    """A room-bound attempt without a client must not confuse a cold cache with a verified unlock."""
    config, paths = Config(), _runtime_paths(tmp_path)
    async with live_tool_room_policy(config, paths, (_ORIGIN,), None):
        policy = active_lock_policy()
        assert policy is not None
        assert policy.is_fail_closed
    observe_room_settings_event(
        paths,
        _ORIGIN,
        {"type": ROOM_SETTINGS_EVENT_TYPE, "state_key": "allowed_models", "content": {}},
    )
    async with live_tool_room_policy(config, paths, (_ORIGIN,), None):
        assert active_lock_policy() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("origin_room_ids", [(), (_ROOM_B,)], ids=["legacy-watch", "authored-in-target"])
async def test_trigger_triage_checks_watched_rooms_live_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    origin_room_ids: tuple[str, ...],
) -> None:
    """A disallowed judge never sees the watched room's event, even when the target is unlocked."""
    config = _trigger_config(tmp_path)
    client = RoomStateHomeserver().client()
    client.rooms = {_ROOM_A: Mock(), _ROOM_B: Mock()}

    def read_state(room_id: str, event_type: str, state_key: str) -> nio.RoomGetStateEventResponse:
        content = {"value": ["cheap"]} if room_id == _ROOM_A else {}
        return nio.RoomGetStateEventResponse(content, event_type, state_key, room_id)

    client.room_get_state_event.side_effect = read_state
    bot = _bot(client=client)
    service = ReactiveTriggerService(
        runtime_paths=runtime_paths_for(config),
        config_provider=lambda: config,
        bots=lambda: {"research": bot},
        memberships=Mock(),
    )
    rule = _rule(triage=TriageSpec(instructions="Review", judgment="default")).model_copy(
        update={"origin_room_ids": origin_room_ids},
    )
    store = service.store
    assert store is not None
    store.create_trigger(rule)
    store.enqueue_firing(rule.trigger_id, "event", _room_event())
    for access in ("source", "target"):
        monkeypatch.setattr(
            f"mindroom.reactive_triggers.service.check_reactive_{access}_access",
            AsyncMock(return_value=None),
        )
    evaluator = Mock()
    monkeypatch.setattr("mindroom.reactive_triggers.triage.create_judgment_evaluator", evaluator)
    await service.drain_due_firings_once()
    evaluator.assert_not_called()
    firing = store.get_firing(1)
    assert firing is not None
    assert firing.status == "triaged_no"
    assert firing.triage_reason == "room_model_lock"
    assert sorted(call.args for call in client.room_get_state_event.await_args_list) == sorted(
        (room_id, *STATE) for room_id in (*origin_room_ids, _ROOM_A)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unverified_side",
    [None, "source", "target"],
    ids=["incompatible-lock", "source-timeout", "target-timeout"],
)
async def test_one_shot_trigger_requires_a_verified_compatible_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unverified_side: str | None,
) -> None:
    """A transient Matrix failure leaves this one-shot firing retryable, not terminally skipped."""
    config = _trigger_config(tmp_path)
    for access in ("source", "target"):
        monkeypatch.setattr(
            f"mindroom.reactive_triggers.dispatch.check_reactive_{access}_access",
            AsyncMock(return_value=None),
        )
    send = AsyncMock()
    monkeypatch.setattr("mindroom.reactive_triggers.dispatch.send_matrix_message", send)
    state = RoomStateHomeserver()
    state.events[STATE] = {"value": ["cheap"]}
    destination = RoomStateHomeserver()
    destination.events[STATE] = {"value": ["default"]}
    source, target = state.client(), destination.client()
    if unverified_side is not None:
        (source if unverified_side == "source" else target).room_get_state_event.side_effect = TimeoutError
    result = await dispatch_reactive_trigger(
        rule=_rule().model_copy(update={"once": True}),
        firing=_firing(),
        triage_reason=None,
        store=Mock(),
        source_bot=_bot(client=source),
        target_bot=_bot(client=target),
        config=config,
        runtime_paths=runtime_paths_for(config),
        memberships=Mock(),
    )
    expected = ("retry", "room_model_lock_unverified") if unverified_side else ("skipped", "room_model_lock")
    assert (result.status, result.reason) == expected
    send.assert_not_awaited()
