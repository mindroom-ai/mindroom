"""Composed graph recall uses a single writer, a scoped read, and one bounded selection."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from mindroom.ai import ai_response
from mindroom.ai_policy import require_embedder_allowed
from mindroom.config.main import Config
from mindroom.config.personal_agents import PersonalAgentRoster, PersonalAgentRosterEntry
from mindroom.config.resolution import memory_backend, team_memory_backend
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.config.worker_projection import worker_config_data
from mindroom.knowledge_graph.episodes import render_episodes
from mindroom.knowledge_graph.names import entity_names
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.knowledge_graph.store import set_knowledge_graph_store
from mindroom.llm.runs import RunStatus
from mindroom.memory.functions import add_agent_memory, build_memory_prompt_parts, search_agent_memories
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.session_ids import create_session_id
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, build_requester_execution_identity
from mindroom.turn_restrictions import UNATTENDED_TURN_RESTRICTIONS
from tests.delegation_helpers import approval_calls_for, approval_executor, respond, resume, turn_tool_context
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fixture_helpers import test_runtime_paths as make_runtime_paths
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

_MODELS = {"default": {"provider": "openai", "id": "test-model"}}
_GRAPH_TEXT = "The Atlas observatory is operational."
_FILE_TEXT = "The Atlas observatory requires a checklist."
_QUERY = "Atlas observatory"


def _config(selector: object, *, private: bool = False, **extra: object) -> Config:
    agent = {"display_name": "Mind", "knowledge_graph": True, "tools": ["memory"]}
    if private:
        agent["private"] = {"per": "user"}
    return Config.model_validate(
        {
            "models": _MODELS,
            "defaults": {"tools": []},
            "agents": {"mind": agent},
            "knowledge_graph": {"model": "default"},
            "memory": {"backend": selector},
            **extra,
        },
    )


def _turn(paths: RuntimePaths, who: str = "alice") -> ResponseTurnContext:
    requester = f"@{who}:example.test"
    identity = build_requester_execution_identity(agent_name="mind", runtime_paths=paths, requester_id=requester)
    return replace(make_turn_context("mind", requester_id=requester), prompt=_QUERY, execution_identity=identity)


@pytest.fixture
def graph_search(monkeypatch: pytest.MonkeyPatch) -> Iterator[AsyncMock]:
    """Include a superseded hit even on automatic reads to exercise recall's defensive check."""
    search = AsyncMock(return_value=[FACT, replace(FACT, fact=_GRAPH_TEXT, invalid_at=None)])
    monkeypatch.setattr(_Store, "search_facts", search)
    set_knowledge_graph_store(_Store())
    yield search
    set_knowledge_graph_store(None)


@pytest.mark.parametrize(
    ("selector", "writer"),
    [
        ("knowledge_graph", "none"),
        ("file+knowledge_graph", "file"),
        ("mem0+knowledge_graph", "mem0"),
    ],
)
def test_composed_selector_round_trips_and_only_writer_reaches_worker_and_team(selector: str, writer: str) -> None:
    """Raw config retains opt-in; CRUD, team memory and worker config retain only the writer."""
    config = _config(selector)
    assert Config.model_validate(config.authored_model_dump()).memory.backend == selector
    assert memory_backend(config, "mind") == team_memory_backend(config, ["mind"]) == writer
    assert memory_backend(config, None) == writer
    assert worker_config_data(config.runtime_model_dump())["memory"] == {"backend": writer}


@pytest.mark.parametrize(
    "selector",
    [[], ["file", "knowledge_graph"], "file+file", "file+mem0", "none+knowledge_graph", "plugin:notes+knowledge_graph"],
)
def test_invalid_combinations_are_not_selectors(selector: object) -> None:
    """Only the three canonical graph selectors are valid; there can never be an ambiguous writer."""
    with pytest.raises(ValidationError, match="backend"):
        _config(selector)


def test_explicit_graph_opt_out_is_not_reenabled_by_memory_choice() -> None:
    """An override that needs a graph must not silently undo an authored false."""
    with pytest.raises(ValidationError, match="needs knowledge_graph: true"):
        _config("file+knowledge_graph", agents={"mind": {"display_name": "Mind", "knowledge_graph": False}})


def test_unexpanded_personal_overrides_cannot_disable_a_required_graph() -> None:
    """Validate effective personal overrides before a requester provisions a generated agent."""
    with pytest.raises(ValidationError, match=r"personal_agents\.pet.*needs knowledge_graph: true"):
        _config(
            "file",
            personal_agents={
                "pet": {
                    "agent": {"display_name": "Pet", "knowledge_graph": True},
                    "users": {
                        "@alice:example.test": {"memory_backend": "file+knowledge_graph", "knowledge_graph": False},
                    },
                },
            },
        )


@pytest.mark.parametrize("team", [False, True])
def test_graph_only_and_file_can_share_a_vertex_embedder_except_in_a_mixed_team(team: bool) -> None:
    """Neither agent needs Mem0; only a mixed team falls back to that incompatible writer."""
    data = {
        "memory": {"backend": "file+knowledge_graph", "embedder": {"provider": "vertex_ai"}},
        "knowledge_graph": {"model": "default"},
        "models": _MODELS,
        "defaults": {"knowledge_graph": True},
        "agents": {
            "mind": {"display_name": "Mind"},
            "reader": {
                "display_name": "Reader",
                "memory_backend": "knowledge_graph",
            },
        },
        "teams": {"pair": {"display_name": "Pair", "role": "Research", "agents": ["mind", "reader"]}} if team else {},
    }
    if team:
        with pytest.raises(ValidationError, match="does not serve the mem0 memory backend"):
            Config.model_validate(data)
    else:
        config = Config.model_validate(data)
        assert memory_backend(config, "reader") == "none"
        assert memory_backend(config, "mind") == "file"


def test_personal_selection_expands_and_keeps_the_authored_override(tmp_path: Path) -> None:
    """A user's composition replaces the template's writer; only that writer is projected."""
    user = "@alice:example.test"
    paths = make_runtime_paths(tmp_path)
    roster = PersonalAgentRoster(
        entries=[
            PersonalAgentRosterEntry(
                template="pet",
                user_id=user,
                username="alice",
                agent_name="pet_alice",
                matrix_username=None,
                user_display_name="Alice",
                source_room_id="!welcome:example.test",
            ),
        ],
    )
    config = validate_config_with_runtime(
        {
            "models": _MODELS,
            "memory": {"backend": "mem0"},
            "knowledge_graph": {"model": "default"},
            "personal_agents": {
                "pet": {
                    "agent": {"display_name": "Pet", "knowledge_graph": True},
                    "users": {user: {"memory_backend": "file+knowledge_graph"}},
                },
            },
        },
        paths,
        roster=roster,
    )
    assert config.agents["pet_alice"].memory_backend == "file+knowledge_graph"
    assert (
        config.authored_model_dump()["personal_agents"]["pet"]["users"][user]["memory_backend"]
        == "file+knowledge_graph"
    )
    assert worker_config_data(config.runtime_model_dump())["agents"]["pet_alice"]["memory_backend"] == "file"


@pytest.mark.asyncio
async def test_standard_turn_pools_writer_and_graph_without_replaying_evidence_after_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
) -> None:
    """Both sources reach the first request; after reload only writer memory is recalled, not graph history."""
    paths = make_runtime_paths(tmp_path)
    delete_rule = {"match": "knowledge_graph", "arguments": {"action": "delete_fact"}, "action": "require_approval"}
    config = _config("file+knowledge_graph", private=True, tool_approval={"rules": [delete_rule]})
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
    assert FACT.fact not in content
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
    config = _config(
        "file+knowledge_graph",
        agents={"mind": {"display_name": "Mind", "knowledge_graph": True, "tools": ["memory", "calculator"]}},
        tool_approval={"rules": [rule]},
        background_tool_jobs={"enabled": False},
    )
    persist_entity_accounts(config, paths)
    room_id, thread_id = "!room:example.test", "$root"
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="mind",
        requester_id="@alice:example.test",
        room_id=room_id,
        thread_id=thread_id,
        resolved_thread_id=thread_id,
        session_id=create_session_id(room_id, thread_id),
    )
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
    assert '"result": 3.0' in _episode_text(config, turns, "tool_results")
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
    config = _config("none" if restriction == "legacy" else "knowledge_graph", tool_approval={"rules": rules})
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
    config = _config("knowledge_graph", background_tool_jobs={"enabled": False})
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
    assert "(superseded)" in second
    graph_search.assert_awaited_once()


@pytest.mark.asyncio
async def test_graph_timeout_does_not_lose_writer_or_swallow_cancellation(
    tmp_path: Path,
    graph_search: AsyncMock,
) -> None:
    """A slow graph doesn't take down file recall; cancelling the actual turn still cancels the read."""
    paths = make_runtime_paths(tmp_path)
    config = _config("file+knowledge_graph")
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
    config = _config("knowledge_graph", private=True)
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
    config = _config("mem0+knowledge_graph")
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
    config = _config(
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
    judge = Mock(ascore=AsyncMock(return_value=[0.85, 0.95, 0.0]))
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
        assert text.index(_GRAPH_TEXT) < text.index(_FILE_TEXT) < text.index(other_graph)


@pytest.mark.asyncio
async def test_graph_embedding_denial_keeps_keyword_memory_and_reports_policy(
    tmp_path: Path,
    graph_search: AsyncMock,
) -> None:
    """A graph embedder denied by AI policy cannot supply evidence; the local writer remains usable."""
    paths = make_runtime_paths(tmp_path)
    config = _config("file+knowledge_graph", ai_policy={"default": "any", "purposes": {"embedding": []}})
    await add_agent_memory(_FILE_TEXT, "mind", config, paths)

    def require_policy(*_args: object, **_kwargs: object) -> object:
        require_embedder_allowed(config)
        return graph_search.return_value

    graph_search.side_effect = require_policy
    parts = await build_memory_prompt_parts(_QUERY, "mind", config, paths, recall_graph=True)
    assert "blocked by AI policy" in parts.ephemeral_recall
    assert _GRAPH_TEXT not in parts.ephemeral_recall
    assert _FILE_TEXT in parts.transient_turn_context
