"""Composed graph recall uses a single writer, a scoped read, and one bounded selection."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.ai import ai_response
from mindroom.ai_policy import require_embedder_allowed
from mindroom.config.main import Config
from mindroom.knowledge_graph.episodes import render_episodes
from mindroom.knowledge_graph.names import entity_names
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.knowledge_graph.store import set_knowledge_graph_store
from mindroom.llm.runs import RunStatus
from mindroom.memory.functions import add_agent_memory, build_memory_prompt_parts, search_agent_memories
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.run_metadata_keys import GRAPH_RECALL_RUN_METADATA_KEY
from mindroom.session_ids import create_session_id
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, build_requester_execution_identity
from mindroom.turn_restrictions import UNATTENDED_TURN_RESTRICTIONS
from tests.delegation_helpers import approval_calls_for, approval_executor, respond, resume, turn_tool_context
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fixture_helpers import test_runtime_paths as make_runtime_paths
from tests.support.composable_graph_memory import composed_graph_config
from tests.support.turn_mocks import install_model_providers, make_turn_context, make_visible_message
from tests.test_knowledge_graph_tool import FACT, FACT_ID, _Store
from tests.test_memory_file_backend import _semantic_index

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.knowledge_graph.store import EpisodeKind
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.session_storage.store import LoggedRun

_GRAPH_TEXT = "The Atlas observatory is operational."
_FILE_TEXT = "The Atlas observatory requires a checklist."
_QUERY = "Atlas observatory"


def _turn(paths: RuntimePaths, who: str = "alice") -> ResponseTurnContext:
    requester = f"@{who}:example.test"
    identity = build_requester_execution_identity(agent_name="mind", runtime_paths=paths, requester_id=requester)
    return replace(make_turn_context("mind", requester_id=requester), prompt=_QUERY, execution_identity=identity)


@pytest.fixture
def graph_search(monkeypatch: pytest.MonkeyPatch) -> Iterator[AsyncMock]:
    """Return a current fact from the graph service boundary."""
    search = AsyncMock(return_value=[replace(FACT, fact=_GRAPH_TEXT, invalid_at=None)])
    monkeypatch.setattr(_Store, "search_facts", search)
    set_knowledge_graph_store(_Store())
    yield search
    set_knowledge_graph_store(None)


@pytest.mark.asyncio
async def test_standard_turn_pools_writer_and_graph_without_replaying_evidence_after_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
) -> None:
    """Both sources reach the first request; after reload only writer memory is recalled, not graph history."""
    paths = make_runtime_paths(tmp_path)
    delete_rule = {"match": "knowledge_graph", "arguments": {"action": "delete_fact"}, "action": "require_approval"}
    config = composed_graph_config("file+knowledge_graph", private=True, tool_approval={"rules": [delete_rule]})
    persist_entity_accounts(config, paths)
    ctx = replace(_turn(paths), supports_native_tool_approval=True)
    await add_agent_memory(_FILE_TEXT, "mind", config, paths, execution_identity=ctx.execution_identity)
    model = ScriptedModel([answer(_GRAPH_TEXT), answer("Done.")])
    install_model_providers(monkeypatch, {"default": model})

    result = await ai_response(ctx, paths, config)
    assert result.completed is not None, result.text
    (first,) = model.requests
    content = "\n".join(str(message.content) for message in first.messages)
    graph_search.assert_awaited_once()
    scope = graph_search.await_args.args[0]
    assert scope == graph_scope("mind", config, paths, ctx.execution_identity)
    assert scope != graph_scope("mind", config, paths, _turn(paths, "bob").execution_identity)
    assert f"[agent file] {_FILE_TEXT}" in content
    assert _GRAPH_TEXT in content
    assert "valid since" in content
    assert "tool_results: room" in content
    assert FACT_ID not in content
    assert {tool.name for tool in first.tools} >= {"knowledge_graph", "search_knowledge_base", "memory"}

    store = create_session_storage("mind", config, paths, ctx.execution_identity)
    assert ctx.session_id is not None
    conversation = _episode_text(config, store.logged_runs(ctx.session_id), "conversation")
    assert _QUERY in conversation
    assert _GRAPH_TEXT not in conversation

    reload = config.authored_model_dump()
    reload["agents"]["mind"]["memory_backend"] = "file"
    updated = Config.model_validate(reload)
    replayed = await ai_response(replace(ctx, prompt="Atlas checklist"), paths, updated)
    assert replayed.completed is not None, replayed.text
    graph_search.assert_awaited_once()
    second = model.requests[-1]
    assert not any(m.is_turn_context and _GRAPH_TEXT in m.get_content_string() for m in second.messages)
    writer = await search_agent_memories(_QUERY, "mind", updated, paths, execution_identity=ctx.execution_identity)
    assert [row["memory"] for row in writer.results] == [_FILE_TEXT]


def _matrix_identity() -> ToolExecutionIdentity:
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


@pytest.mark.parametrize("has_facts", [False, True], ids=["empty-graph", "recalled"])
@pytest.mark.asyncio
async def test_todo_receipt_remains_visible_but_is_not_graph_evidence_after_recall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    *,
    has_facts: bool,
) -> None:
    """A real todo write echoes its model-selected title; only an ordinary turn keeps it as evidence."""
    if not has_facts:
        graph_search.return_value = []
    paths = make_runtime_paths(tmp_path)
    config = composed_graph_config(
        "file+knowledge_graph",
        agents={"mind": {"display_name": "Mind", "knowledge_graph": True, "tools": ["todo"]}},
        background_tool_jobs={"enabled": False},
    )
    identity = _matrix_identity()
    persist_entity_accounts(config, paths)
    model = ScriptedModel([calls(tool_call("todo", "save", action="add", title=_GRAPH_TEXT)), answer("Done.")])
    install_model_providers(monkeypatch, {"default": model})

    result = await respond("mind", _QUERY, config=config, runtime_paths=paths, identity=identity)
    assert isinstance(result, str)
    assert result.endswith("Done.")
    graph_search.assert_awaited_once()
    assert identity.session_id is not None
    turns = create_session_storage("mind", config, paths, identity).logged_runs(identity.session_id)
    [turn] = turns
    finished = turn.run
    assert bool((finished.metadata or {}).get(GRAPH_RECALL_RUN_METADATA_KEY)) is has_facts
    [tool] = finished.tools or []
    receipt = tool.result
    assert receipt is not None
    assert receipt.startswith("Created:")
    assert _GRAPH_TEXT in receipt
    assert any(receipt in message.get_content_string() for message in model.requests[-1].messages)
    evidence = _episode_text(config, turns, "tool_results")
    if has_facts:
        assert evidence == ""
    else:
        assert "call todo(" in evidence
        assert receipt in evidence


@pytest.mark.parametrize("reload", [None, "approval", "generation", "unattended"])
@pytest.mark.asyncio
async def test_approval_continues_with_the_same_selected_evidence_only_if_still_authorized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    reload: str | None,
) -> None:
    """An unrelated approval resumes the selected pool, not a new search or an old graph after revocation."""
    paths = make_runtime_paths(tmp_path)
    rule = {"match": "calculate", "action": "require_approval"}
    config = composed_graph_config(
        "file+knowledge_graph",
        agents={"mind": {"display_name": "Mind", "knowledge_graph": True, "tools": ["memory", "calculator"]}},
        tool_approval={"rules": [rule]},
        background_tool_jobs={"enabled": False},
    )
    persist_entity_accounts(config, paths)
    identity = _matrix_identity()
    await add_agent_memory(_FILE_TEXT, "mind", config, paths, execution_identity=identity)
    prompt = f"{_QUERY}: our new dome arrived today. Also, add 1 and 2."
    model = ScriptedModel([calls(tool_call("calculate", "sum", action="add", a=1, b=2)), answer(_GRAPH_TEXT)])
    install_model_providers(monkeypatch, {"default": model})
    paused = await respond("mind", prompt, config=config, runtime_paths=paths, identity=identity)
    assert isinstance(paused, PausedAttempt), paused
    sent = next(message for message in model.requests[0].messages if _GRAPH_TEXT in message.get_content_string())
    assert _FILE_TEXT in sent.get_content_string()
    store = create_session_storage("mind", config, paths, identity)
    saved = store.get_run(paused.run_id)
    assert saved is not None
    assert any(message.id == sent.id and message.ephemeral for message in saved.messages)
    assert all(message["id"] != sent.id for message in replace(saved, status=RunStatus.cancelled).to_dict()["messages"])

    data = config.authored_model_dump()
    if reload == "approval":
        data["tool_approval"]["rules"].append({"match": "knowledge_graph", "action": "require_approval"})
    elif reload == "generation":
        data["knowledge_graph"]["generation"] = 1
    current = Config.model_validate(data)
    result = await resume(
        approval_executor(current, paths),
        paused,
        approval_calls_for(paused, default_agent="mind", toolkit_names={"calculate": "calculator"}),
        agent_name="mind",
        identity=identity,
        config=current,
        runtime_paths=paths,
        decisions={"sum": True},
        request_body=prompt,
        turn_restrictions=UNATTENDED_TURN_RESTRICTIONS if reload == "unattended" else None,
    )
    assert isinstance(result, CompletedApprovalRun), result
    graph_search.assert_awaited_once()
    replayed = [message for message in model.requests[1].messages if _GRAPH_TEXT in message.get_content_string()]
    assert [(message.id, message.content) for message in replayed] == (
        [(sent.id, sent.content)] if reload is None else []
    )
    finished = store.get_run(paused.run_id)
    assert finished is not None
    assert all(message.id != sent.id for message in finished.messages)
    turns = store.logged_runs(paused.session_id)
    assert "our new dome arrived today" in _episode_text(config, turns, "conversation")
    assert (finished.metadata or {}).get(GRAPH_RECALL_RUN_METADATA_KEY) is True
    assert any('"result": 3.0' in (tool.result or "") for tool in finished.tools or [])
    assert _episode_text(config, turns, "tool_results") == ""
    assert _GRAPH_TEXT not in _episode_text(config, turns, "conversation")


def _episode_text(config: Config, turns: list[LoggedRun], kind: EpisodeKind) -> str:
    return "\n".join(
        item.episode.body
        for item in render_episodes(
            turns,
            thread_kind="conversation",
            episode_kind=kind,
            agent_name="mind",
            settings=config.knowledge_graph.ingest,
            names=entity_names(config, {}),
            display_names={},
        )
    )


@pytest.mark.parametrize("restriction", ["legacy", "approval_search", "approval_index", "filter", "narrowed"])
@pytest.mark.asyncio
async def test_implicit_read_requires_an_unrestricted_standard_graph_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    restriction: str,
) -> None:
    """Tool-only graphs, withheld tools and graph read approval never make an implicit graph request."""
    approvals = {
        "approval_search": {"match": "knowledge_graph", "arguments": {"action": "search"}},
        "approval_index": {"match": "search_knowledge_base"},
    }
    rules = [{**approvals[restriction], "action": "require_approval"}] if restriction in approvals else []
    config = composed_graph_config(
        "none" if restriction == "legacy" else "knowledge_graph",
        tool_approval={"rules": rules},
    )
    paths = make_runtime_paths(tmp_path)
    persist_entity_accounts(config, paths)
    ctx = replace(_turn(paths), supports_native_tool_approval=True)
    if restriction == "narrowed":
        ctx = replace(ctx, tool_names=())
    if restriction == "filter":
        ctx = replace(ctx, tool_function_filter=lambda fn: fn.name != "knowledge_graph")
    model = ScriptedModel([answer("Done.")])
    install_model_providers(monkeypatch, {"default": model})

    result = await ai_response(ctx, paths, config)
    assert result.completed is not None, result.text
    if restriction == "approval_search":
        assert "knowledge_graph" in {tool.name for tool in model.requests[0].tools}
    graph_search.assert_not_awaited()
    assert not any(_GRAPH_TEXT in str(message.content) for message in model.requests[0].messages)


@pytest.mark.asyncio
async def test_unattended_turn_keeps_history_and_explicit_graph_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
) -> None:
    """A capability restriction disables implicit recall, not thread history or an allowed tool call."""
    config = composed_graph_config("knowledge_graph", background_tool_jobs={"enabled": False})
    paths = make_runtime_paths(tmp_path)
    persist_entity_accounts(config, paths)
    requester = "@alice:example.test"
    room, thread = "!room:example.test", "$root"
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="mind",
        requester_id=requester,
        room_id=room,
        thread_id=thread,
        resolved_thread_id=thread,
        session_id=create_session_id(room, thread),
    )
    ctx = replace(
        make_turn_context(
            "mind",
            session_id=identity.session_id,
            room_id=room,
            thread_id=thread,
            requester_id=requester,
        ),
        reply_to_event_id="$next",
        thread_history=[make_visible_message(sender=requester, body="The telescope arrived today.", event_id=thread)],
        prompt=_QUERY,
        execution_identity=identity,
    )
    call = tool_call("knowledge_graph", "read", action="search", query=_QUERY)
    graph_search.return_value = [FACT]
    model = ScriptedModel([calls(call), answer("Done.")])
    install_model_providers(monkeypatch, {"default": model})
    tool_context = turn_tool_context(config, paths, identity).with_turn_restrictions(UNATTENDED_TURN_RESTRICTIONS)
    with tool_runtime_context(tool_context):
        result = await ai_response(ctx, paths, config)

    assert result.completed is not None, result.text
    first, second = (
        "\n".join(message.get_content_string() for message in request.messages) for request in model.requests
    )
    assert "The telescope arrived today." in first
    assert _GRAPH_TEXT not in first
    assert FACT.fact in second
    assert "valid 2026-01-05 until 2026-03-09" in second
    graph_search.assert_awaited_once()


@pytest.mark.asyncio
async def test_graph_timeout_does_not_lose_writer_or_swallow_cancellation(
    tmp_path: Path,
    graph_search: AsyncMock,
) -> None:
    """A slow graph doesn't take down file recall; cancelling the actual turn still cancels the read."""
    paths = make_runtime_paths(tmp_path)
    config = composed_graph_config("file+knowledge_graph")
    await add_agent_memory(_FILE_TEXT, "mind", config, paths)
    reading = asyncio.Event()

    async def pending(*_args: object, **_kwargs: object) -> None:
        reading.set()
        await asyncio.Event().wait()

    graph_search.side_effect = pending
    parts = await build_memory_prompt_parts(_QUERY, "mind", config, paths, recall_graph=True)
    assert _FILE_TEXT in (parts.transient_turn_context + parts.ephemeral_recall)
    assert _GRAPH_TEXT not in parts.ephemeral_recall

    reading.clear()
    task = asyncio.create_task(build_memory_prompt_parts(_QUERY, "mind", config, paths, recall_graph=True))
    await asyncio.wait_for(reading.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_graph_only_needs_a_private_identity_and_never_writes_memory(
    tmp_path: Path,
    graph_search: AsyncMock,
) -> None:
    """An unresolved private caller does not fall back; a resolved caller reads without a writer."""
    config = composed_graph_config("knowledge_graph", private=True)
    paths = make_runtime_paths(tmp_path)
    unresolved = await build_memory_prompt_parts(_QUERY, "mind", config, paths, recall_graph=True)
    assert _GRAPH_TEXT not in unresolved.ephemeral_recall
    graph_search.assert_not_awaited()

    identity = _turn(paths).execution_identity
    assert await add_agent_memory(_FILE_TEXT, "mind", config, paths, execution_identity=identity) is None
    recalled = await build_memory_prompt_parts(_QUERY, "mind", config, paths, identity, recall_graph=True)
    assert _GRAPH_TEXT in recalled.ephemeral_recall
    assert not recalled.session_preamble
    assert not (await search_agent_memories(_QUERY, "mind", config, paths, execution_identity=identity)).results


@pytest.mark.asyncio
async def test_mem0_composition_reads_and_writes_only_its_resolved_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
) -> None:
    """The real Mem0 adapter searches and writes Mem0, and only prompt assembly searches the graph."""
    config = composed_graph_config("mem0+knowledge_graph")
    paths = make_runtime_paths(tmp_path)
    mem0 = Mock(search=AsyncMock(return_value={"results": [{"id": "rec-1", "memory": _FILE_TEXT}]}), add=AsyncMock())
    monkeypatch.setattr("mindroom.memory._backend.create_memory_instance", AsyncMock(return_value=mem0))
    await add_agent_memory(_FILE_TEXT, "mind", config, paths)
    mem0.add.assert_awaited_once()
    graph_search.assert_not_awaited()

    recalled = await build_memory_prompt_parts(_QUERY, "mind", config, paths, recall_graph=True)
    assert _GRAPH_TEXT in recalled.ephemeral_recall
    assert _FILE_TEXT in recalled.ephemeral_recall
    graph_search.assert_awaited_once()
    mem0.search.assert_awaited_once()


@pytest.mark.parametrize("rerank", [True, False])
@pytest.mark.asyncio
async def test_one_selection_pools_graph_and_semantic_file_hits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    rerank: bool,
) -> None:
    """Duplicate evidence keeps its graph provenance, candidates are pooled once, and the fallback is source-fair."""
    config = composed_graph_config(
        "file+knowledge_graph",
        memory={
            "backend": "file+knowledge_graph",
            "search": {"mode": "semantic", "rerank": rerank},
        },
        reranker={"provider": "cohere", "model": "test-rerank"},
    )
    paths = make_runtime_paths(tmp_path)
    _semantic_index(monkeypatch, [(_GRAPH_TEXT, 0.99), (_FILE_TEXT, 0.95), ("Oversized " * 1000, 0.94)])
    other_graph = "The Atlas telescope is rented."
    graph_search.return_value.append(replace(FACT, fact=other_graph, invalid_at=None))
    judge = Mock(ascore=AsyncMock(return_value=[0.85, 0.0, 0.95]))
    monkeypatch.setattr("mindroom.knowledge.utils.build_reranker", AsyncMock(return_value=judge))

    parts = await build_memory_prompt_parts(_QUERY, "mind", config, paths, recall_graph=True)
    text = parts.ephemeral_recall
    assert text.count(_GRAPH_TEXT) == 1
    assert f"[knowledge graph] {_GRAPH_TEXT}" in text
    assert "Oversized" not in text
    if rerank:
        judge.ascore.assert_awaited_once()
        assert judge.ascore.await_args.args[0] == _QUERY
        assert text.index(_FILE_TEXT) < text.index(_GRAPH_TEXT)
        assert other_graph not in text
    else:
        judge.ascore.assert_not_awaited()
        assert text.index(_GRAPH_TEXT) < text.index(other_graph) < text.index(_FILE_TEXT)


@pytest.mark.asyncio
async def test_late_graph_duplicate_keeps_earliest_interleaved_rank_and_graph_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
) -> None:
    """Writer rank one keeps its early slot but carries the real graph rank-six hit and recall marker."""
    config = composed_graph_config(
        "file+knowledge_graph",
        memory={"backend": "file+knowledge_graph", "search": {"mode": "semantic"}},
    )
    paths = make_runtime_paths(tmp_path)
    graph_only = [f"Atlas has feature number {n}." for n in range(5)]
    graph_search.return_value = [
        *(replace(FACT, fact=text, invalid_at=None, sources=(), source_count=0) for text in graph_only),
        replace(FACT, fact=_GRAPH_TEXT, invalid_at=None),
    ]
    writer_duplicate = _GRAPH_TEXT.upper().replace(" ", "   ")
    _semantic_index(monkeypatch, [(writer_duplicate, 0.99), (_FILE_TEXT, 0.95)])

    parts = await build_memory_prompt_parts(_QUERY, "mind", config, paths, recall_graph=True)

    text = parts.ephemeral_recall
    assert text.count(_GRAPH_TEXT) == 1
    assert writer_duplicate not in text
    assert f"[knowledge graph] {_GRAPH_TEXT}" in text
    assert "tool_results: room" in text
    assert text.index(graph_only[0]) < text.index(_GRAPH_TEXT) < text.index(graph_only[1]) < text.index(_FILE_TEXT)
    assert graph_only[2] in text
    assert graph_only[3] not in text
    assert parts.graph_recall_scope == graph_scope("mind", config, paths, None).graph_name


@pytest.mark.asyncio
async def test_graph_embedding_denial_keeps_keyword_memory_and_reports_policy(
    tmp_path: Path,
    graph_search: AsyncMock,
) -> None:
    """A graph embedder denied by AI policy cannot supply evidence; the local writer remains usable."""
    paths = make_runtime_paths(tmp_path)
    config = composed_graph_config("file+knowledge_graph", ai_policy={"default": "any", "purposes": {"embedding": []}})
    await add_agent_memory(_FILE_TEXT, "mind", config, paths)

    def require_policy(*_args: object, **_kwargs: object) -> object:
        require_embedder_allowed(config)
        return graph_search.return_value

    graph_search.side_effect = require_policy
    parts = await build_memory_prompt_parts(_QUERY, "mind", config, paths, recall_graph=True)
    assert "blocked by AI policy" in parts.ephemeral_recall
    assert _GRAPH_TEXT not in parts.ephemeral_recall
    assert _FILE_TEXT in parts.transient_turn_context
