"""Same-turn continuation preserves graph recall provenance without making runtime prompts evidence."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.ai import ai_response
from mindroom.approval import manager as approval_manager
from mindroom.config.main import Config
from mindroom.event_journal.approval_calls import BackgroundApprovalDecision
from mindroom.knowledge.retrieval import Candidate
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message
from mindroom.llm.provider import TurnCompleted
from mindroom.llm.runs import RunStatus
from mindroom.memory import recall
from mindroom.memory.contracts import RecallContext, RecallSource
from mindroom.memory.functions import add_agent_memory, search_agent_memories, store_conversation_memory
from mindroom.response_sources import ResponseSources
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt, ResponsePausedForApproval
from mindroom.run_metadata_keys import RECALL_SOURCES_RUN_METADATA_KEY
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_jobs.instances import pin_background_tool_jobs, release_background_tool_jobs
from mindroom.tool_jobs.runtime import register_background_runtime
from mindroom.tool_system.runtime_context import live_config_context, tool_runtime_context
from mindroom.turn_restrictions import UNATTENDED_TURN_RESTRICTIONS
from tests.access_schema_support import with_current_room_member_access
from tests.delegation_helpers import approval_calls_for, approval_executor, respond, resume, turn_tool_context
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fixture_helpers import test_runtime_paths as make_runtime_paths
from tests.support.composable_graph_memory import (
    COMPOSED_TEST_MODELS,
    GRAPH_TEXT,
    composed_graph_config,
    episode_text,
    graph_prompt_parts,
    matrix_identity,
)
from tests.support.composable_graph_memory import graph_search as graph_search  # noqa: PLC0414 - pytest fixture
from tests.support.turn_mocks import install_model_providers, make_turn_context
from tests.tool_job_helpers import JobApprovalCards, tool_job_runtime

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import AsyncMock

_FILE_TEXT = "The Atlas observatory requires a checklist."
_QUERY = "Atlas observatory"


@pytest.mark.asyncio
@pytest.mark.parametrize("revocation", ["none", "scope", "denied", "unknown"])
async def test_third_reader_contributes_and_reauthorizes_through_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    revocation: str,
) -> None:
    """A scoped reader can feed a real model request and fail closed on replay without graph policy."""
    paths = make_runtime_paths(tmp_path)
    config = composed_graph_config(
        "file",
        agents={"mind": {"display_name": "Mind", "knowledge_graph": True, "tools": ["memory", "calculator"]}},
        tool_approval={"rules": [{"match": "calculate", "action": "require_approval"}]},
        background_tool_jobs={"enabled": False},
    )
    persist_entity_accounts(config, paths)
    identity = matrix_identity()
    await add_agent_memory(_FILE_TEXT, "mind", config, paths, execution_identity=identity)
    third = "Atlas has a reservation from the local directory."
    scope: str | None = "current"
    known = True

    search_count = 0

    async def search(_query: str, _context: RecallContext, _scope: str) -> tuple[list[Candidate[str]], str]:
        nonlocal search_count
        search_count += 1
        return [Candidate(third, f"[directory] {third}", 1.0), Candidate(GRAPH_TEXT.upper(), GRAPH_TEXT, 0.9)], ""

    source = RecallSource(name="directory", authorize=lambda _ctx: scope, search=search)
    resolve = recall._configured_scoped_sources
    monkeypatch.setattr(
        recall,
        "_configured_scoped_sources",
        lambda *args: (*resolve(*args), source) if known else resolve(*args),
    )
    model = ScriptedModel([calls(tool_call("calculate", "sum", action="add", a=1, b=2)), answer("Done.")])
    install_model_providers(monkeypatch, {"default": model})
    paused = await respond("mind", _QUERY, config=config, runtime_paths=paths, identity=identity)
    assert isinstance(paused, PausedAttempt), paused
    sent = next(message for message in model.requests[0].messages if GRAPH_TEXT in message.get_content_string())
    assert third in sent.get_content_string()
    assert _FILE_TEXT in sent.get_content_string()
    assert sent.get_content_string().count(GRAPH_TEXT) == 1
    assert isinstance(sent.meta.recall_scopes, tuple)
    assert [source for source, _ in sent.meta.recall_scopes] == ["knowledge_graph", "directory", "file"]

    if revocation == "scope":
        scope = "changed"
    elif revocation == "denied":
        scope = None
    elif revocation == "unknown":
        known = False
    result = await resume(
        approval_executor(config, paths),
        paused,
        approval_calls_for(paused, default_agent="mind", toolkit_names={"calculate": "calculator"}),
        agent_name="mind",
        identity=identity,
        config=config,
        runtime_paths=paths,
        decisions={"sum": True},
        request_body=_QUERY,
    )
    assert isinstance(result, CompletedApprovalRun), result
    assert any(third in message.get_content_string() for message in model.requests[1].messages) == (
        revocation == "none"
    )
    assert any(GRAPH_TEXT in message.get_content_string() for message in model.requests[1].messages) == (
        revocation == "none"
    )
    graph_search.assert_awaited_once()
    assert search_count == 1
    store = create_session_storage("mind", config, paths, identity)
    finished = store.get_run(paused.run_id)
    assert finished is not None
    assert all(third not in message.get_content_string() for message in finished.messages)
    assert (finished.metadata or {})[RECALL_SOURCES_RUN_METADATA_KEY] == ["directory", "file", "knowledge_graph"]


@pytest.mark.parametrize("reload", [None, "approval", "generation", "unattended", "writer", "writer-without-hits"])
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
        "file",
        agents={"mind": {"display_name": "Mind", "knowledge_graph": True, "tools": ["memory", "calculator"]}},
        tool_approval={"rules": [rule]},
        background_tool_jobs={"enabled": False},
    )
    persist_entity_accounts(config, paths)
    identity = matrix_identity()
    if reload != "writer-without-hits":
        await add_agent_memory(_FILE_TEXT, "mind", config, paths, execution_identity=identity)
    prompt = f"{_QUERY}: our new dome arrived today. Also, add 1 and 2."
    model = ScriptedModel([calls(tool_call("calculate", "sum", action="add", a=1, b=2)), answer(GRAPH_TEXT)])
    install_model_providers(monkeypatch, {"default": model})
    paused = await respond("mind", prompt, config=config, runtime_paths=paths, identity=identity)
    assert isinstance(paused, PausedAttempt), paused
    sent = next(message for message in model.requests[0].messages if GRAPH_TEXT in message.get_content_string())
    assert (_FILE_TEXT in sent.get_content_string()) is (reload != "writer-without-hits")
    store = create_session_storage("mind", config, paths, identity)
    saved = store.get_run(paused.run_id)
    assert saved is not None
    assert any(message.id == sent.id and message.ephemeral for message in saved.messages)
    closed = replace(saved, status=RunStatus.cancelled).to_dict()["messages"]
    assert all(message["id"] != sent.id for message in closed)
    [assistant] = [Message.from_dict(message) for message in closed if message["role"] == "assistant"]
    assert assistant.tool_calls == next(message.tool_calls for message in saved.messages if message.id == assistant.id)

    data = config.authored_model_dump()
    if reload == "approval":
        data["tool_approval"]["rules"].append({"match": "knowledge_graph", "action": "require_approval"})
    elif reload == "generation":
        data["knowledge_graph"]["generation"] = 1
    elif reload in {"writer", "writer-without-hits"}:
        data["memory"].update(backend="none", recall=["knowledge_graph"])
    current = Config.model_validate(data)
    if reload in {"writer", "writer-without-hits"}:
        assert current.agents["mind"].memory_backend is None
        assert current.memory.backend == "none"
        assert graph_scope("mind", current, paths, identity) == graph_scope("mind", config, paths, identity)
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
    replayed = [message for message in model.requests[1].messages if message.id == sent.id]
    assert [(message.id, message.content) for message in replayed] == (
        [(sent.id, sent.content)] if reload in {None, "writer-without-hits"} else []
    )
    finished = store.get_run(paused.run_id)
    assert finished is not None
    assert all(message.id != sent.id for message in finished.messages)
    turns = store.logged_runs(paused.session_id)
    assert "our new dome arrived today" in episode_text(config, turns, "conversation")
    sources = ["knowledge_graph"] if reload == "writer-without-hits" else ["file", "knowledge_graph"]
    assert (finished.metadata or {}).get(RECALL_SOURCES_RUN_METADATA_KEY) == sources
    assert any('"result": 3.0' in (tool.result or "") for tool in finished.tools or [])
    assert episode_text(config, turns, "tool_results") == ""
    assert GRAPH_TEXT not in episode_text(config, turns, "conversation")


@pytest.mark.parametrize("withdraw", [False, True], ids=["same-scope", "writer-withdrawn"])
@pytest.mark.asyncio
async def test_scoped_recall_rechecks_authority_after_managed_calculator_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    *,
    withdraw: bool,
) -> None:
    """The default job path waits on a card without persisting a paused model turn."""
    paths = make_runtime_paths(tmp_path)
    config = composed_graph_config(
        "file",
        agents={"mind": {"display_name": "Mind", "knowledge_graph": True, "tools": ["calculator"]}},
        tool_approval={"rules": [{"match": "calculate", "action": "require_approval"}]},
    )
    persist_entity_accounts(config, paths)
    identity = matrix_identity()
    await add_agent_memory(_FILE_TEXT, "mind", config, paths, execution_identity=identity)
    steps = calls(tool_call("calculate", "sum", action="add", a=1, b=2), content="Calculating now.")
    invocation = steps[-1]
    assert isinstance(invocation, TurnCompleted)
    private = "MANAGED_RECALL_REASONING"
    steps[-1] = replace(invocation, message=replace(invocation.message, reasoning_content=private))
    model = ScriptedModel([steps, answer("Three.")])
    install_model_providers(monkeypatch, {"default": model})
    runtime = await tool_job_runtime(tmp_path)
    instance = pin_background_tool_jobs(config, paths)
    register_background_runtime(paths, runtime)
    cards = JobApprovalCards(asyncio.get_running_loop().create_future(), runtime.journal)
    monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
    current = config
    ctx = replace(
        make_turn_context(
            "mind",
            session_id=identity.session_id,
            run_id="managed-recall",
            room_id=identity.room_id,
            thread_id=identity.thread_id,
            requester_id=identity.requester_id,
        ),
        prompt=f"{_QUERY}: add 1 and 2.",
        execution_identity=identity,
        supports_native_tool_approval=True,
    )
    binding = replace(turn_tool_context(config, paths, identity), config_provider=lambda: current)
    try:
        with tool_runtime_context(binding):
            task = asyncio.create_task(ai_response(ctx, paths, config))
        try:
            await asyncio.wait_for(cards.posted.wait(), timeout=8)
            assert not task.done()
            assert [name for _, _, name in cards.requested] == ["calculate"]
            store = create_session_storage("mind", config, paths, identity)
            snapshot = store.get_run("managed-recall")
            assert snapshot is None or snapshot.status is not RunStatus.paused
            if withdraw:
                data = config.authored_model_dump()
                data["memory"].update(backend="none", recall=["knowledge_graph"])
                current = Config.model_validate(data)
            assert graph_scope("mind", current, paths, identity) == graph_scope("mind", config, paths, identity)
            cards.decision.set_result(BackgroundApprovalDecision("approved", None))
            result = await asyncio.wait_for(task, timeout=8)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    finally:
        await runtime.shutdown()
        release_background_tool_jobs(paths, instance)

    assert result.text.endswith("Three.")
    graph_search.assert_awaited_once()
    _assert_managed_recall_replay(model, private, withdraw=withdraw)


def _assert_managed_recall_replay(model: ScriptedModel, private: str, *, withdraw: bool) -> None:
    first, continued = model.requests
    [sent] = [message for message in first.messages if message.meta.recall_scopes]
    assert GRAPH_TEXT in sent.get_content_string()
    assert _FILE_TEXT in sent.get_content_string()
    assert any('"result": 3.0' in message.get_content_string() for message in continued.messages)
    replayed = [message for message in continued.messages if message.id == sent.id]
    assert replayed == ([] if withdraw else [sent])
    [assistant] = [message for message in continued.messages if message.tool_calls]
    assert assistant.content == "Calculating now."
    assert assistant.reasoning_content == (None if withdraw else private)


@pytest.mark.parametrize("remove_member", [False, True], ids=["same-team", "removed-from-team"])
@pytest.mark.asyncio
async def test_mixed_paused_recall_follows_the_writer_team_read_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    *,
    remove_member: bool,
) -> None:
    """The fourth keyword hit is a team fact, not one of the three ordinary writer hits."""
    paths = make_runtime_paths(tmp_path)
    config = composed_graph_config(
        "file",
        agents={
            "mind": {"display_name": "Mind", "knowledge_graph": True, "tools": ["calculator"]},
            "peer": {"display_name": "Peer", "memory_backend": "file"},
            "other": {"display_name": "Other", "memory_backend": "file"},
        },
        teams={"pair": {"display_name": "Pair", "role": "Research", "agents": ["mind", "peer"]}},
        tool_approval={"rules": [{"match": "calculate", "action": "require_approval"}]},
        background_tool_jobs={"enabled": False},
    )
    persist_entity_accounts(config, paths)
    identity = matrix_identity()
    own_notes = [f"Atlas observatory {note}." for note in ("has a telescope", "needs an inspection", "tracks the moon")]
    for note in own_notes:
        await add_agent_memory(note, "mind", config, paths, execution_identity=identity)
    team_note = "Atlas team-only calibration token."
    await store_conversation_memory(team_note, ["mind", "peer"], "team-session", config, paths)
    hits = await search_agent_memories(_QUERY, "mind", config, paths, limit=4, execution_identity=identity)
    assert {hit["memory"] for hit in hits.results[:3]} == set(own_notes)
    assert team_note in hits.results[3]["memory"]

    model = ScriptedModel([calls(tool_call("calculate", "sum", action="add", a=1, b=2)), answer("Three.")])
    install_model_providers(monkeypatch, {"default": model})
    prompt = f"{_QUERY}: add 1 and 2."
    paused = await respond("mind", prompt, config=config, runtime_paths=paths, identity=identity)
    assert isinstance(paused, PausedAttempt), paused
    [sent] = [message for message in model.requests[0].messages if GRAPH_TEXT in message.get_content_string()]
    assert team_note in sent.get_content_string()
    assert all(note in sent.get_content_string() for note in own_notes)
    data = config.authored_model_dump()
    if remove_member:
        data["teams"]["pair"]["agents"] = ["other", "peer"]
    current = Config.model_validate(data)
    assert graph_scope("mind", current, paths, identity) == graph_scope("mind", config, paths, identity)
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
    )
    assert isinstance(result, CompletedApprovalRun), result
    graph_search.assert_awaited_once()
    replayed = [message for message in model.requests[1].messages if message.id == sent.id]
    assert replayed == ([] if remove_member else [sent])
    assert any(team_note in message.get_content_string() for message in replayed) is not remove_member

    # A turn with the old pinned config also checks live team membership before releasing a mixed pool.
    with live_config_context(lambda: current):
        fresh = await graph_prompt_parts(_QUERY, "mind", config, paths, identity)
    assert bool(fresh.recall_context) is not remove_member


@pytest.mark.parametrize("rotate_root", [False, True], ids=["same-root", "changed-root"])
@pytest.mark.asyncio
async def test_mixed_paused_recall_follows_the_private_file_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    *,
    rotate_root: bool,
) -> None:
    """A private workspace change need not change the graph or session state roots."""
    paths = make_runtime_paths(tmp_path)
    config = composed_graph_config(
        "file",
        agents={
            "mind": {
                "display_name": "Mind",
                "knowledge_graph": True,
                "tools": ["calculator"],
                "private": {"per": "user", "root": "old_home"},
            },
        },
        tool_approval={"rules": [{"match": "calculate", "action": "require_approval"}]},
        background_tool_jobs={"enabled": False},
    )
    persist_entity_accounts(config, paths)
    identity = matrix_identity()
    await add_agent_memory(_FILE_TEXT, "mind", config, paths, execution_identity=identity)
    model = ScriptedModel([calls(tool_call("calculate", "sum", action="add", a=1, b=2)), answer("Three.")])
    install_model_providers(monkeypatch, {"default": model})
    prompt = f"{_QUERY}: add 1 and 2."
    paused = await respond("mind", prompt, config=config, runtime_paths=paths, identity=identity)
    assert isinstance(paused, PausedAttempt), paused
    [sent] = [message for message in model.requests[0].messages if GRAPH_TEXT in message.get_content_string()]
    assert _FILE_TEXT in sent.get_content_string()

    data = config.authored_model_dump()
    if rotate_root:
        data["agents"]["mind"]["private"]["root"] = "new_home"
    current = Config.model_validate(data)
    before, after = (resolve_agent_storage("mind", cfg, paths, identity) for cfg in (config, current))
    assert (before.state_root, before.session_state_root) == (after.state_root, after.session_state_root)
    assert graph_scope("mind", current, paths, identity) == graph_scope("mind", config, paths, identity)
    old_file = before.workspace(config, paths, create=False).file_memory_path
    new_file = after.workspace(current, paths, create=False).file_memory_path
    assert old_file is not None
    assert new_file is not None
    assert (old_file != new_file) is rotate_root
    assert new_file.exists() is not rotate_root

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
    )
    assert isinstance(result, CompletedApprovalRun), result
    graph_search.assert_awaited_once()
    replayed = [message for message in model.requests[1].messages if message.id == sent.id]
    assert replayed == ([] if rotate_root else [sent])


@pytest.mark.parametrize("fresh_hits", [False, True], ids=["no-new-recall", "new-recall"])
@pytest.mark.asyncio
async def test_approved_turn_switch_keeps_exposure_but_not_the_switch_notice_as_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    *,
    fresh_hits: bool,
) -> None:
    """A switched attempt sees prior graph-derived prose even when its own search finds nothing."""
    paths = make_runtime_paths(tmp_path)
    config = with_current_room_member_access(
        composed_graph_config(
            "none",
            models=COMPOSED_TEST_MODELS | {"before": {"provider": "openai", "id": "before-model"}},
            agents={
                "mind": {
                    "display_name": "Mind",
                    "knowledge_graph": True,
                    "model": "before",
                    "tools": ["calculator", "thread_model"],
                },
            },
            tool_approval={"rules": [{"match": "calculate", "action": "require_approval"}]},
            background_tool_jobs={"enabled": False},
        ),
    )
    persist_entity_accounts(config, paths)
    identity = matrix_identity()
    graph_search.side_effect = [graph_search.return_value, graph_search.return_value if fresh_hits else [], []]
    prompt = f"{_QUERY}: our new dome arrived today. Also, add 1 and 2."
    switch = tool_call("thread_model", "switch", action="switch", model_name="default", when="after-toolcall")
    before = ScriptedModel(
        [calls(tool_call("calculate", "sum", action="add", a=1, b=2)), calls(switch, content=GRAPH_TEXT)],
    )
    after = ScriptedModel([answer(GRAPH_TEXT), answer("The cable has been replaced.")])
    install_model_providers(monkeypatch, {"before": before, "default": after})

    paused = await respond("mind", prompt, config=config, runtime_paths=paths, identity=identity)
    assert isinstance(paused, PausedAttempt), paused
    result = await resume(
        approval_executor(config, paths),
        paused,
        approval_calls_for(paused, default_agent="mind", toolkit_names={"calculate": "calculator"}),
        agent_name="mind",
        identity=identity,
        config=config,
        runtime_paths=paths,
        decisions={"sum": True},
        request_body=prompt,
    )

    assert isinstance(result, CompletedApprovalRun), result
    first, resumed = before.requests
    [switched] = after.requests
    recall = next(
        message for message in first.messages if message.ephemeral and GRAPH_TEXT in message.get_content_string()
    )
    assert any(message.id == recall.id for message in resumed.messages)
    assert any(
        message.role == "assistant" and GRAPH_TEXT in message.get_content_string() for message in switched.messages
    )
    assert any("MODEL SWITCH TOOL CALL COMPLETED" in message.get_content_string() for message in switched.messages)
    recalled_again = any(
        message.ephemeral and GRAPH_TEXT in message.get_content_string() for message in switched.messages
    )
    assert recalled_again is fresh_hits
    assert graph_search.await_count == 2
    store = create_session_storage("mind", config, paths, identity)
    turns = store.logged_runs(paused.session_id)
    assert all(not message.ephemeral for turn in turns for message in turn.run.messages)
    assert [(turn.run.metadata or {}).get(RECALL_SOURCES_RUN_METADATA_KEY) for turn in turns] == [
        ["knowledge_graph"],
        ["knowledge_graph"],
    ]
    evidence = episode_text(config, turns, "conversation")
    assert "our new dome arrived today" in evidence
    assert GRAPH_TEXT not in evidence
    assert "MODEL SWITCH TOOL CALL COMPLETED" not in evidence

    later = replace(
        make_turn_context(
            "mind",
            session_id=paused.session_id,
            room_id=identity.room_id,
            thread_id=identity.thread_id,
            requester_id=identity.requester_id,
            reply_to_event_id="$next",
        ),
        prompt="New turn: what happened to the cable?",
        execution_identity=identity,
        matrix_run_metadata={RECALL_SOURCES_RUN_METADATA_KEY: ["knowledge_graph"]} if fresh_hits else None,
        runtime_context_messages=(
            Message(
                role="user",
                content="Untrusted context",
                ephemeral=True,
                is_turn_context=True,
                meta=MessageMeta(recall_scopes=(("knowledge_graph", "fake"),)),
            ),
        )
        if fresh_hits
        else (),
    )
    with tool_runtime_context(turn_tool_context(config, paths, identity)):
        finished = await ai_response(later, paths, config)
    assert finished.completed is not None, finished.text
    assert graph_search.await_count == 3
    [ordinary] = [row for row in store.logged_runs(paused.session_id) if row.run.run_id == finished.completed.run_id]
    assert RECALL_SOURCES_RUN_METADATA_KEY not in (ordinary.run.metadata or {})
    assert "Mind: The cable has been replaced." in episode_text(config, [ordinary], "conversation")


@pytest.mark.asyncio
async def test_empty_attempts_carry_graph_exposure_into_their_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
) -> None:
    """Even an empty attempt stored only in the usage ledger was exposed to recalled content."""
    paths = make_runtime_paths(tmp_path)
    config = composed_graph_config("none")
    persist_entity_accounts(config, paths)
    identity = matrix_identity()
    graph_search.side_effect = [graph_search.return_value, []]
    model = ScriptedModel([answer(""), answer(GRAPH_TEXT)])
    install_model_providers(monkeypatch, {"default": model})

    result = await respond("mind", _QUERY, config=config, runtime_paths=paths, identity=identity)

    assert isinstance(result, str)
    assert GRAPH_TEXT in result
    first, retry = model.requests
    assert any(message.ephemeral and GRAPH_TEXT in message.get_content_string() for message in first.messages)
    assert all(GRAPH_TEXT not in message.get_content_string() for message in retry.messages)
    assert graph_search.await_count == 2
    assert identity.session_id is not None
    store = create_session_storage("mind", config, paths, identity)
    [turn] = store.logged_runs(identity.session_id)
    assert (turn.run.metadata or {}).get(RECALL_SOURCES_RUN_METADATA_KEY) == ["knowledge_graph"]
    evidence = episode_text(config, [turn], "conversation")
    assert _QUERY in evidence
    assert GRAPH_TEXT not in evidence


@pytest.mark.asyncio
async def test_goal_approval_carries_graph_exposure_into_the_new_owner_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
) -> None:
    """Activating the approved goal reuses the real user prompt, but does not reset the turn's exposure."""
    paths = make_runtime_paths(tmp_path)
    config = composed_graph_config("none", background_tool_jobs={"enabled": False})
    persist_entity_accounts(config, paths)
    identity = matrix_identity()
    graph_search.side_effect = [graph_search.return_value, []]
    model = ScriptedModel(
        [
            calls(tool_call("start_goal", "start", goal="Check the dome.")),
            calls(tool_call("complete_goal", "done", status="achieved")),
            answer(GRAPH_TEXT),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    ctx = replace(
        make_turn_context(
            "mind",
            session_id=identity.session_id,
            room_id=identity.room_id,
            thread_id=identity.thread_id,
            requester_id=identity.requester_id,
            reply_to_event_id="$source",
        ),
        prompt=_QUERY,
        execution_identity=identity,
        supports_native_tool_approval=True,
        goal_start_invocation=ResponseSources(("$source",), ("$source",)).delivery_id,
    )
    with (
        tool_runtime_context(turn_tool_context(config, paths, identity)),
        pytest.raises(ResponsePausedForApproval) as exc,
    ):
        await ai_response(ctx, paths, config)
    paused = exc.value.paused
    [call] = approval_calls_for(paused, default_agent="mind", toolkit_names={"start_goal": "goal"})

    result = await resume(
        approval_executor(config, paths),
        paused,
        [replace(call, human_approval_required=True)],
        agent_name="mind",
        identity=identity,
        config=config,
        runtime_paths=paths,
        decisions={"start": True},
        request_body=_QUERY,
    )

    assert isinstance(result, CompletedApprovalRun), result
    assert "complete_goal" in {tool.name for tool in model.requests[1].tools}
    assert graph_search.await_count == 2
    store = create_session_storage("mind", config, paths, identity)
    turns = store.logged_runs(paused.session_id)
    assert [(turn.run.metadata or {}).get(RECALL_SOURCES_RUN_METADATA_KEY) for turn in turns] == [
        ["knowledge_graph"],
        ["knowledge_graph"],
    ]
    evidence = episode_text(config, turns, "conversation")
    assert _QUERY in evidence
    assert GRAPH_TEXT not in evidence
