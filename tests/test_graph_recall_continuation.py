"""Same-turn continuation preserves graph recall provenance without making runtime prompts evidence."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from mindroom.ai import ai_response
from mindroom.config.main import Config
from mindroom.knowledge.retrieval import Candidate
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunStatus
from mindroom.memory import recall
from mindroom.memory.contracts import RecallContext, RecallSource
from mindroom.memory.functions import add_agent_memory
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.response_sources import ResponseSources
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt, ResponsePausedForApproval
from mindroom.run_metadata_keys import RECALL_SOURCES_RUN_METADATA_KEY
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_restrictions import UNATTENDED_TURN_RESTRICTIONS
from tests.access_schema_support import with_current_room_member_access
from tests.delegation_helpers import approval_calls_for, approval_executor, respond, resume, turn_tool_context
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.providers.anthropic_family_support import isolated_provider_environment, route_provider, sse_reply
from tests.providers.golden_support import Wire, streamed_reply
from tests.providers.openai_family_support import openai_family_adapter
from tests.runtime_fixture_helpers import test_runtime_paths as make_runtime_paths
from tests.support.composable_graph_memory import (
    COMPOSED_TEST_MODELS,
    GRAPH_TEXT,
    composed_graph_config,
    episode_text,
    matrix_identity,
)
from tests.support.composable_graph_memory import graph_search as graph_search  # noqa: PLC0414 - pytest fixture
from tests.support.turn_mocks import install_model_providers, make_turn_context

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import AsyncMock

    from mindroom.llm.provider import ModelProvider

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
    assert [source for source, _ in sent.meta.recall_scopes] == ["knowledge_graph", "directory"]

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
        "file",
        agents={"mind": {"display_name": "Mind", "knowledge_graph": True, "tools": ["memory", "calculator"]}},
        tool_approval={"rules": [rule]},
        background_tool_jobs={"enabled": False},
    )
    persist_entity_accounts(config, paths)
    identity = matrix_identity()
    await add_agent_memory(_FILE_TEXT, "mind", config, paths, execution_identity=identity)
    prompt = f"{_QUERY}: our new dome arrived today. Also, add 1 and 2."
    model = ScriptedModel([calls(tool_call("calculate", "sum", action="add", a=1, b=2)), answer(GRAPH_TEXT)])
    install_model_providers(monkeypatch, {"default": model})
    paused = await respond("mind", prompt, config=config, runtime_paths=paths, identity=identity)
    assert isinstance(paused, PausedAttempt), paused
    sent = next(message for message in model.requests[0].messages if GRAPH_TEXT in message.get_content_string())
    assert _FILE_TEXT in sent.get_content_string()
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
    replayed = [message for message in model.requests[1].messages if GRAPH_TEXT in message.get_content_string()]
    assert [(message.id, message.content) for message in replayed] == (
        [(sent.id, sent.content)] if reload is None else []
    )
    finished = store.get_run(paused.run_id)
    assert finished is not None
    assert all(message.id != sent.id for message in finished.messages)
    turns = store.logged_runs(paused.session_id)
    assert "our new dome arrived today" in episode_text(config, turns, "conversation")
    assert (finished.metadata or {}).get(RECALL_SOURCES_RUN_METADATA_KEY) == ["file", "knowledge_graph"]
    assert any('"result": 3.0' in (tool.result or "") for tool in finished.tools or [])
    assert episode_text(config, turns, "tool_results") == ""
    assert GRAPH_TEXT not in episode_text(config, turns, "conversation")


@pytest.mark.parametrize(
    ("mode", "revoked"),
    [
        ("strict", True),
        ("strict", False),
        ("fallback", True),
        ("fallback", False),
        ("fallback-again", True),
        ("drop_block", True),
        ("manual", True),
        ("manual", False),
    ],
)
@pytest.mark.asyncio
async def test_paused_graph_revocation_drops_only_invalid_signed_tool_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    mode: str,
    revoked: bool,
) -> None:
    """Reauthorize a real paused tool turn, then inspect the Claude SDK's serialized request."""
    paths = make_runtime_paths(tmp_path)
    config = composed_graph_config(
        "none",
        agents={"mind": {"display_name": "Mind", "knowledge_graph": True, "tools": ["calculator"]}},
        tool_approval={"rules": [{"match": "calculate", "action": "require_approval"}]},
        background_tool_jobs={"enabled": False},
    )
    persist_entity_accounts(config, paths)
    identity = matrix_identity()
    prompt = f"{_QUERY}: add 1 and 2."
    thinking = [
        {"type": "thinking", "thinking": "Calculate the sum.", "signature": "sig-before-approval"},
        {"type": "redacted_thinking", "data": "opaque-before-approval"},
    ]
    call = {"type": "tool_use", "name": "calculate", "id": "toolu_sum", "input": {"action": "add", "a": 1, "b": 2}}
    again = mode == "fallback-again"
    next_call = {**call, "id": "toolu_next", "input": {"action": "add", "a": 3, "b": 4}}
    fresh_thinking = {"type": "thinking", "thinking": "Calculate again.", "signature": "sig-after-revocation"}
    replies = [sse_reply([*thinking, call], stop_reason="tool_use")]
    if again:
        replies.append(sse_reply([fresh_thinking, next_call], stop_reason="tool_use"))
    wire = Wire(*replies, sse_reply([{"type": "text", "text": "Done."}]))
    route = "anthropic" if mode == "drop_block" else "bedrock_claude"
    settings = (
        {"id": "anthropic.claude-sonnet-4-5", "extra_kwargs": {"thinking": {"type": "enabled", "budget_tokens": 1024}}}
        if mode == "manual"
        else {}
    )
    with isolated_provider_environment():
        provider: ModelProvider = route_provider(route, tmp_path / "claude", wire, **settings)
        primary_wire = None
        if mode.startswith("fallback"):
            provider, primary_wire = _with_unavailable_claude_primary(provider, tmp_path)
        install_model_providers(monkeypatch, {"default": provider})
        paused = await respond("mind", prompt, config=config, runtime_paths=paths, identity=identity)
        assert isinstance(paused, PausedAttempt), paused
        assert len(wire.requests) == 1
        assert GRAPH_TEXT in str(wire.body()["messages"])
        data = config.authored_model_dump()
        if revoked:
            data["memory"].pop("recall", None)
        current = Config.model_validate(data)
        approve = partial(
            resume,
            approval_executor(current, paths),
            agent_name="mind",
            identity=identity,
            config=current,
            runtime_paths=paths,
            request_body=prompt,
        )
        result = await approve(
            paused,
            approval_calls_for(paused, default_agent="mind", toolkit_names={"calculate": "calculator"}),
            decisions={"toolu_sum": True},
        )
        if again:
            assert isinstance(result, PausedAttempt), result
            result = await approve(
                result,
                approval_calls_for(result, default_agent="mind", toolkit_names={"calculate": "calculator"}),
                decisions={"toolu_next": True},
                approval_id="next-approval",
            )

    assert isinstance(result, CompletedApprovalRun), result
    graph_search.assert_awaited_once()
    assert len(wire.requests) == (3 if again else 2)
    if primary_wire is not None:
        assert len(primary_wire.requests) == 1
    resumed = wire.body()["messages"]
    assert (GRAPH_TEXT in str(resumed)) is not revoked
    blocks = [
        {key: value for key, value in block.items() if key != "cache_control"}
        for message in resumed
        for block in message["content"]
    ]
    _assert_claude_tool_exchange(blocks, [call, next_call] if again else [call])
    expected = [fresh_thinking] if again else ([] if revoked else thinking)
    assert [block for block in blocks if block["type"] in {"thinking", "redacted_thinking"}] == expected
    if mode == "manual":
        manual = settings["extra_kwargs"]["thinking"]
        assert [wire.body(index).get("thinking") for index in range(2)] == [manual, None if revoked else manual]


@pytest.mark.asyncio
async def test_completed_graph_turn_does_not_replay_thinking_bound_to_removed_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
) -> None:
    """A normal follow-up replays valid thinking, not the signature from the removed graph prefix."""
    paths = make_runtime_paths(tmp_path)
    config = composed_graph_config(
        "none",
        agents={"mind": {"display_name": "Mind", "knowledge_graph": True, "tools": ["calculator"]}},
        background_tool_jobs={"enabled": False},
    )
    persist_entity_accounts(config, paths)
    identity = matrix_identity()
    graph_search.side_effect = [graph_search.return_value, []]
    stale = {"type": "thinking", "thinking": "Using recalled evidence.", "signature": "sig-recalled"}
    fresh = {"type": "thinking", "thinking": "Calculate now.", "signature": "sig-fresh"}
    call = {"type": "tool_use", "name": "calculate", "id": "toolu_sum", "input": {"action": "add", "a": 1, "b": 2}}
    binding = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}
    wire = Wire(
        sse_reply([stale, {"type": "text", "text": "First answer."}]),
        sse_reply([fresh, call], stop_reason="tool_use"),
        sse_reply([{"type": "text", "text": "Second answer."}]),
    )
    with isolated_provider_environment():
        provider = route_provider("anthropic", tmp_path / "claude", wire, extra_kwargs={"thinking": binding})
        install_model_providers(monkeypatch, {"default": provider})
        first = await respond("mind", _QUERY, config=config, runtime_paths=paths, identity=identity)
        second = await respond("mind", "Add 1 and 2.", config=config, runtime_paths=paths, identity=identity)

    assert first == "First answer."
    assert isinstance(second, str)
    assert second.endswith("Second answer.")
    assert graph_search.await_count == 2
    assert len(wire.requests) == 3
    assert GRAPH_TEXT in str(wire.body(0)["messages"])
    for index, expected in [(1, []), (2, [fresh])]:
        body = wire.body(index)
        assert body["thinking"] == binding
        assert GRAPH_TEXT not in str(body["messages"])
        assert [
            {key: value for key, value in block.items() if key != "cache_control"}
            for message in body["messages"]
            for block in message["content"]
            if block["type"] == "thinking"
        ] == expected


@pytest.mark.parametrize("revoked", [True, False], ids=["revoked", "authorized"])
@pytest.mark.asyncio
async def test_responses_scoped_reasoning_stops_replaying_when_evidence_is_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    *,
    revoked: bool,
) -> None:
    """Exercise stateless encrypted replay through real approval and next-turn SDK requests."""
    paths = make_runtime_paths(tmp_path)
    config = composed_graph_config(
        "none",
        agents={"mind": {"display_name": "Mind", "knowledge_graph": True, "tools": ["calculator"]}},
        tool_approval={"rules": [{"match": "calculate", "action": "require_approval"}]},
        background_tool_jobs={"enabled": False},
    )
    persist_entity_accounts(config, paths)
    identity = matrix_identity()
    graph_search.side_effect = [graph_search.return_value, []]
    stale = _encrypted_reasoning("recalled")
    fresh = _encrypted_reasoning("after_approval")
    call = {
        "type": "function_call",
        "id": "fc_sum",
        "call_id": "call_sum",
        "name": "calculate",
        "arguments": '{"action":"add","a":1,"b":2}',
        "status": "completed",
    }
    wire = Wire(
        _responses_reply("first", stale, _responses_answer("before", "Calculating."), call),
        _responses_reply("second", fresh, _responses_answer("after", "Done.")),
        _responses_reply("third", _responses_answer("next", "Next answer.")),
    )
    prompt = f"{_QUERY}: add 1 and 2."
    with isolated_provider_environment():
        provider = openai_family_adapter(
            {
                "provider": "openai",
                "id": "gpt-6.2-sol",
                "api": "responses",
                "extra_kwargs": {
                    "store": False,
                    "api_key": "test-key",
                    "extra_body": {"conversation": "conv_authored"},
                },
            },
            tmp_path,
            wire.respond,
        )
        install_model_providers(monkeypatch, {"default": provider})
        paused = await respond("mind", prompt, config=config, runtime_paths=paths, identity=identity)
        assert isinstance(paused, PausedAttempt), paused
        assert wire.body()["store"] is False
        assert GRAPH_TEXT in str(wire.body()["input"])
        assert "reasoning.encrypted_content" in wire.body()["include"]
        data = config.authored_model_dump()
        if revoked:
            data["memory"].pop("recall", None)
        current = Config.model_validate(data)
        result = await resume(
            approval_executor(current, paths),
            paused,
            approval_calls_for(paused, default_agent="mind", toolkit_names={"calculate": "calculator"}),
            agent_name="mind",
            identity=identity,
            config=current,
            runtime_paths=paths,
            decisions={"fc_sum": True},
            request_body=prompt,
        )
        assert isinstance(result, CompletedApprovalRun), result
        await respond("mind", "Next question.", config=current, runtime_paths=paths, identity=identity)

    assert len(wire.requests) == 3
    replayed = wire.body(1)["input"]
    assert (GRAPH_TEXT in str(replayed)) is not revoked
    assert [item["call_id"] for item in replayed if item.get("type") == "function_call"] == ["call_sum"]
    [output] = [item for item in replayed if item.get("type") == "function_call_output"]
    assert output["call_id"] == "call_sum"
    assert '"result": 3.0' in output["output"]
    assert "Calculating." in str(replayed)
    assert [item for item in replayed if item.get("type") == "reasoning"] == ([] if revoked else [stale])
    follow_up = wire.body(2)["input"]
    assert GRAPH_TEXT not in str(follow_up)
    assert "Done." in str(follow_up)
    assert [item for item in follow_up if item.get("type") == "reasoning"] == ([fresh] if revoked else [])
    # Responses appends the request and reply to the named conversation: never attach a scoped request to it.
    assert "conversation" not in wire.body(0)
    assert wire.body(1).get("conversation") == ("conv_authored" if revoked else None)
    assert wire.body(2)["conversation"] == "conv_authored"


def _encrypted_reasoning(key: str) -> dict[str, Any]:
    return {"type": "reasoning", "id": f"rs_{key}", "summary": [], "encrypted_content": f"opaque-{key}"}


def _responses_answer(key: str, text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "id": f"msg_{key}",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _responses_reply(key: str, *items: dict[str, Any]) -> httpx.Response:
    return streamed_reply(
        {
            "id": f"resp_{key}",
            "object": "response",
            "created_at": 1,
            "model": "gpt-6.2-sol",
            "status": "completed",
            "output": list(items),
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {"input_tokens": 6000, "output_tokens": 10, "total_tokens": 6010},
        },
    )


def _assert_claude_tool_exchange(blocks: list[dict[str, object]], calls: list[dict[str, object]]) -> None:
    """Every retained tool call is paired with its own result once and in order."""
    assert [block for block in blocks if block["type"] == "tool_use"] == calls
    results = [block for block in blocks if block["type"] == "tool_result"]
    assert [block["tool_use_id"] for block in results] == [call["id"] for call in calls]
    for block, amount in zip(results, (3.0, 7.0), strict=False):
        assert f'"result": {amount}' in str(block["content"])


def _with_unavailable_claude_primary(provider: ModelProvider, root: Path) -> tuple[ModelProvider, Wire]:
    """Exercise the real fallback pipeline over two SDK transports."""
    busy = {"type": "error", "error": {"type": "overloaded_error", "message": "Busy"}}
    wire = Wire(httpx.Response(503, json=busy))
    primary = route_provider("anthropic", root / "primary", wire)
    return WrappedProvider(
        primary,
        partial(
            fallback_stream,
            model_name="default",
            cooldown_key=str(root / "primary"),
            chain=[ChainModel("backup", None, lambda: provider, str(root / "backup"))],
        ),
    ), wire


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
