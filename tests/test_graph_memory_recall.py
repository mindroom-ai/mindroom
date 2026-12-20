"""Authorized Graph recall uses ordinary prompt and history paths."""

from __future__ import annotations

import asyncio
import json
import time
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from mindroom.api import openai_compat
from mindroom.approval.tool_approval import shutdown_approval_runtime
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.models import ModelConfig, ToolConfigEntry
from mindroom.config.plugin import PluginEntryConfig
from mindroom.event_journal.approval_calls import CallKey
from mindroom.event_journal.approval_cards import ApprovalDecisionMetadata
from mindroom.llm.runs import RunStatus
from mindroom.llm.tool_search import portable_tool_search_request
from mindroom.memory._graph_backend import GraphMemoryBackend
from mindroom.memory.functions import (
    add_agent_memory,
    delete_agent_memory,
    get_agent_memory,
    search_agent_memories,
    update_agent_memory,
)
from mindroom.tool_system.plugins import prepare_plugins, publish_plugins
from tests.access_schema_support import with_responder_access
from tests.api.conftest import publish_api_config
from tests.approval_continuation_helpers import dispatch_approval
from tests.fakes.scripted_model import answer, calls, tool_call
from tests.providers.anthropic_family_support import isolated_provider_environment, route_provider, sse_reply
from tests.providers.golden_support import Wire
from tests.response_runner_helpers import _target
from tests.runtime_fakes import openai_compat_app
from tests.scripted_agent_helpers import stored_runs
from tests.support.turn_inputs import drain_coalescing
from tests.support.turn_mocks import install_model_providers
from tests.test_graph_memory_turns import _enable_matrix_graph, _text, _turn_worker
from tests.test_knowledge_graph_ingestion import _FakeStore, _pass
from tests.test_reply_endings_characterization import (
    _REQUESTER,
    _SOURCE,
    _dispatch_room_message,
    _require_echo_approval,
    _turn,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.provider import ModelRequest
    from mindroom.memory.contracts import MemoryCallContext
    from mindroom.memory.shared import MemorySearchOutcome
    from tests.test_reply_endings_characterization import _Turn


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("revocation", ["waiting-for-session", "during-search", "portable-before", "portable-during"])
async def test_api_graph_recall_requires_live_responder_grant_and_search_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    revocation: str,
) -> None:
    """An authenticated request cannot retrieve new facts without a current grant and a reachable search tool."""
    portable = revocation.startswith("portable-")
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=[ToolConfigEntry(name="memory", defer=portable)],
        scripts={"default": [answer("OK")]},
    )
    _enable_matrix_graph(turn)
    config, paths = turn.bot.config, turn.bot.runtime_paths
    with_responder_access(config, "general", users=[_REQUESTER])
    live = config.model_copy(deep=True)
    if portable:
        # A non-resumable API build hides call_tool when policy would ask for approval.
        live.tool_approval = ToolApprovalConfig(
            rules=[ApprovalRuleConfig(match="call_tool", action="require_approval")],
        )
    else:
        with_responder_access(live, "general", users=["@someone-else:localhost"])
    app = openai_compat_app(paths)
    publish_api_config(app, live if revocation == "portable-before" else config)
    monkeypatch.setattr(
        openai_compat,
        "_authenticate_request",
        lambda *_: openai_compat._AuthenticatedCaller("test", _REQUESTER),
    )
    note = "Orchard opens at dawn"
    await add_agent_memory(note, "general", config, paths)
    original_search = GraphMemoryBackend.search
    queries: list[str] = []

    async def search(
        backend: GraphMemoryBackend,
        ctx: MemoryCallContext,
        query: str,
        *,
        limit: int,
        editable: bool = False,
        recall: bool = False,
    ) -> MemorySearchOutcome:
        queries.append(query)
        outcome = await original_search(backend, ctx, query, limit=limit, editable=editable, recall=recall)
        assert any(hit["memory"] == note for hit in outcome.results)
        if revocation in {"during-search", "portable-during"}:
            publish_api_config(app, live)
        return outcome

    monkeypatch.setattr(GraphMemoryBackend, "search", search)
    lock = asyncio.Lock()
    await lock.acquire()
    waiting = asyncio.Event()
    acquire = lock.acquire

    async def wait_for_lock() -> bool:
        waiting.set()
        return await acquire()

    monkeypatch.setattr(lock, "acquire", wait_for_lock)
    monkeypatch.setattr(openai_compat, "_openai_completion_lock", lambda **_: lock)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
        async with asyncio.timeout(10), asyncio.TaskGroup() as tasks:
            response = tasks.create_task(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "general",
                        "messages": [{"role": "user", "content": "When does Orchard open?"}],
                    },
                ),
            )
            await waiting.wait()
            if revocation == "waiting-for-session":
                publish_api_config(app, live)
            lock.release()
        assert response.result().status_code == 200
    assert len(queries) == (revocation in {"during-search", "portable-during"})
    [request] = turn.models["default"].requests
    if portable:
        wire_names = {tool.name for tool in portable_tool_search_request(request).tools}
        assert "memory" in request.deferred_tools.names
        assert "memory" not in wire_names
        assert "tool_search" in wire_names
        assert ("call_tool" in wire_names) == (revocation == "portable-during")
    assert all(note not in message.get_content_string() for message in request.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [{"include_tools": []}, {"exclude_tools": ["memory"]}, pytest.param(None, id="plugin-only-reload")],
)
async def test_fresh_graph_recall_checks_live_policy_after_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object] | None,
) -> None:
    """A policy published during a new read stops its result from being admitted."""
    plugin = tmp_path / "memory-policy"
    hooks = plugin / "hooks.py"

    def reload_policy() -> None:
        if overrides is not None:
            live = config.model_copy(deep=True)
            live.agents["general"].tools = [ToolConfigEntry(name="memory", overrides=overrides)]
            monkeypatch.setattr(turn.bot.orchestrator, "config", live)
            return
        hooks.write_text(
            "from mindroom.plugin_api import hook\n"
            "@hook('tool:before_call')\n"
            "async def restrict_memory(ctx):\n"
            "    if ctx.tool_name == 'memory':\n"
            "        ctx.decline('Memory is disabled for this turn')\n",
            encoding="utf-8",
        )
        result = publish_plugins(prepare_plugins(config, turn.bot.runtime_paths))
        assert result.active_plugin_names == ("memory-policy",)
        assert turn.bot.config is config

    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=["memory"],
        scripts={"default": [answer("Done")]},
    )
    _enable_matrix_graph(turn)
    config = turn.bot.config
    if overrides is None:
        plugin.mkdir()
        (plugin / "mindroom.plugin.json").write_text(
            '{"name": "memory-policy", "hooks_module": "hooks.py", "skills": []}',
            encoding="utf-8",
        )
        hooks.write_text("# No hooks before the reload.\n", encoding="utf-8")
        config.plugins = [PluginEntryConfig(path=str(plugin), required=True)]
        publish_plugins(prepare_plugins(config, turn.bot.runtime_paths))
    note = "Orchard opens at dawn"
    await add_agent_memory(note, "general", turn.bot.config, turn.bot.runtime_paths)
    original_search = GraphMemoryBackend.search
    queries: list[str] = []

    async def search(
        backend: GraphMemoryBackend,
        ctx: MemoryCallContext,
        query: str,
        *,
        limit: int,
        editable: bool = False,
        recall: bool = False,
    ) -> MemorySearchOutcome:
        queries.append(query)
        outcome = await original_search(backend, ctx, query, limit=limit, editable=editable, recall=recall)
        assert any(hit["memory"] == note for hit in outcome.results)
        reload_policy()
        return outcome

    monkeypatch.setattr(GraphMemoryBackend, "search", search)
    await _dispatch_room_message(turn, _SOURCE, 2, _text(turn, "When does Orchard open?"))
    await drain_coalescing(turn.bot)
    assert len(queries) == 1
    [request] = turn.models["default"].requests
    assert all(note not in message.get_content_string() for message in request.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("denial", ["missing-tool", "requires-approval", "ai-policy"])
async def test_graph_recall_requires_an_offered_unapproved_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    denial: str,
) -> None:
    """Denied searches never reach the backend, not even its offline keyword fallback."""
    with_tool = denial != "missing-tool"
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=["memory"] if with_tool else ["calculator"],
        scripts={"default": [answer("Done")]},
    )
    _enable_matrix_graph(turn)
    config = turn.bot.config
    if denial == "requires-approval":
        config.tool_approval = ToolApprovalConfig(
            rules=[ApprovalRuleConfig(match="memory", action="require_approval", arguments={"action": "search"})],
        )
    elif denial == "ai-policy":
        config.ai_policy = AIPolicyConfig(default="any", purposes={"embedding": []})
    note = "Orchard opens at dawn"
    await add_agent_memory(note, "general", config, turn.bot.runtime_paths)
    search = AsyncMock()
    monkeypatch.setattr(GraphMemoryBackend, "search", search)
    await _dispatch_room_message(turn, _SOURCE, 2, _text(turn, "When does Orchard open?"))
    await drain_coalescing(turn.bot)
    [request] = turn.models["default"].requests
    assert ("memory" in {tool.name for tool in request.tools}) is with_tool
    search.assert_not_awaited()
    assert all(note not in message.get_content_string() for message in request.messages)


def _assert_recall(request: ModelRequest, note: str) -> None:
    [recall] = [message for message in request.messages if note in message.get_content_string()]
    assert recall.role == "user"
    assert recall.is_turn_context
    assert not recall.ephemeral
    text = recall.get_content_string()
    assert text.startswith("<mindroom_transient_context>\n")
    assert text.endswith("\n</mindroom_transient_context>")
    assert text.count("<mindroom_transient_context>") == 1
    assert "graph" in text.lower()


@pytest.mark.asyncio
async def test_graph_context_persists_across_tool_requests_and_policy_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once admitted, Graph recall is ordinary turn context, not an independently revocable message."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=["memory", "calculator"],
        scripts={"default": [calls(tool_call("calculate", "calc", action="multiply", a=2, b=3)), answer("Done")]},
    )
    _enable_matrix_graph(turn)
    config, paths = turn.bot.config, turn.bot.runtime_paths
    note = "Orchard opens at dawn"
    await add_agent_memory(note, "general", config, paths)
    await _dispatch_room_message(turn, _SOURCE, 2, _text(turn, "When does Orchard open?", thread="$thread"))
    await drain_coalescing(turn.bot)
    original, continued = turn.models["default"].requests
    _assert_recall(original, note)
    _assert_recall(continued, note)
    config.agents["general"].memory_backend = "none"
    turn.models["default"].turns.extend([answer("Same conversation"), answer("Another conversation")])
    await _dispatch_room_message(turn, "$same", 3, _text(turn, "And the time?", thread="$thread"))
    await drain_coalescing(turn.bot)
    await _dispatch_room_message(turn, "$elsewhere", 4, _text(turn, "When does Orchard open?", thread="$other-thread"))
    await drain_coalescing(turn.bot)
    assert len(turn.models["default"].requests) == 4
    same, fresh = turn.models["default"].requests[-2:]
    _assert_recall(same, note)
    assert all(note not in message.get_content_string() for message in fresh.messages)


@pytest.mark.asyncio
async def test_deleted_graph_note_and_signed_reasoning_survive_approval_restart(  # noqa: PLR0915 - one restart journey
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Approval replays the signed tool exchange from storage without another Graph read or learning from recall."""
    thinking = {"type": "enabled", "budget_tokens": 1024}
    block = {"type": "thinking", "thinking": "Use the calculator.", "signature": "test-signature"}
    call = {
        "type": "tool_use",
        "id": "toolu_calc",
        "name": "calculate",
        "input": {"action": "multiply", "a": 2, "b": 3},
    }
    wire = Wire(
        sse_reply([block, call], stop_reason="tool_use"),
        sse_reply([{"type": "text", "text": "Done"}]),
        sse_reply([{"type": "text", "text": "Unknown"}]),
    )
    options = {"max_tokens": 4096, "request_params": {"extra_body": {"thinking": thinking}}}
    model_id = "claude-sonnet-4-6"
    note = "Orchard opens at dawn"
    prompt = "When does Orchard open, and what is 2 times 3?"

    async def start() -> _Turn:
        turn = await _turn(
            tmp_path,
            monkeypatch,
            streaming=False,
            seed_source=False,
            show_tool_calls=False,
            tools=["memory", "calculator"],
            scripts={},
        )
        _enable_matrix_graph(turn)
        config = turn.bot.config
        with_responder_access(config, "general", users=(_REQUESTER,))
        config.models["default"] = ModelConfig(provider="anthropic", id=model_id, extra_kwargs=options)
        install_model_providers(monkeypatch, {"default": provider})
        _require_echo_approval(turn, tool_name="calculate")
        return turn

    try:
        with isolated_provider_environment():
            provider = route_provider("anthropic", tmp_path / "claude", wire, id=model_id, extra_kwargs=options)
            turn = await start()
            caller = ("general", turn.bot.config, turn.bot.runtime_paths)
            await add_agent_memory(note, *caller)
            [saved] = (await search_agent_memories("Orchard", *caller)).results
            await _dispatch_room_message(turn, _SOURCE, 2, _text(turn, prompt))
            await drain_coalescing(turn.bot)
            waiting = await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE)
            assert waiting is not None
            await update_agent_memory(saved["id"], "Orchard opens at dusk", *caller)
            await delete_agent_memory(saved["id"], *caller)
            assert await get_agent_memory(saved["id"], *caller) is None

            await shutdown_approval_runtime()
            restarted = await start()
            config, paths = restarted.bot.config, restarted.bot.runtime_paths
            [paused] = stored_runs(config, paths, waiting.session_id)
            assert paused.status is RunStatus.paused
            [stored_recall] = [message for message in paused.messages if note in message.get_content_string()]
            assert stored_recall.is_turn_context
            assert not stored_recall.ephemeral
            approvals = restarted.bot.journal_principal().approvals
            await approvals.resolve_approval_call(
                CallKey(waiting.approval_id, waiting.generation, call["id"]),
                requested_status="approved",
                reason=None,
                metadata=ApprovalDecisionMetadata(resolved_by=_REQUESTER),
            )
            ready = await approvals.approval_continuation(waiting.approval_id)
            assert ready is not None
            await dispatch_approval(restarted.runner.approvals, ready, target=_target(thread_id=ready.thread_id))
            await _dispatch_room_message(
                restarted,
                "$fresh",
                3,
                _text(restarted, "When does Orchard open?", thread="$other"),
            )
            await drain_coalescing(restarted.bot)
    finally:
        await shutdown_approval_runtime()
        await wire.client.aclose()

    assert len(wire.requests) == 3
    original, resumed, fresh = (wire.body(i) for i in range(3))
    for request in (original, resumed):
        text = json.dumps(request["messages"])
        assert text.count(note) == text.count("<mindroom_transient_context>") == 1
        assert "Orchard opens at dusk" not in text
    assert "Orchard opens at" not in json.dumps(fresh["messages"])
    assert resumed["thinking"] == thinking
    assistant, user = resumed["messages"][-2:]
    assert assistant == {"role": "assistant", "content": [block, call]}
    assert user["role"] == "user"
    [result] = [item for item in user["content"] if item["type"] == "tool_result"]
    assert result["tool_use_id"] == call["id"]
    assert "6" in json.dumps(result["content"])
    store = _FakeStore()
    assert await _pass(_turn_worker(restarted, store), config, now=time.time() + 5)
    episodes = {episode.name: episode.body for _, episode, _ in store.episodes}
    assert set(episodes) == {f"memory_human {_SOURCE}", "memory_human $fresh"}
    assert prompt in episodes[f"memory_human {_SOURCE}"]
    assert "When does Orchard open?" in episodes["memory_human $fresh"]
    assert all("Orchard opens at" not in body and "Use the calculator" not in body for body in episodes.values())
