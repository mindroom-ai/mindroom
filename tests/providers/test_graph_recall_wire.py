"""SDK wire replay after scoped graph evidence leaves a turn."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from mindroom.config.main import Config
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from tests.delegation_helpers import approval_calls_for, approval_executor, respond, resume
from tests.identity_helpers import persist_entity_accounts
from tests.providers.anthropic_family_support import isolated_provider_environment, route_provider, sse_reply
from tests.providers.golden_support import Wire, streamed_reply
from tests.providers.openai_family_support import openai_family_adapter
from tests.runtime_fixture_helpers import test_runtime_paths as make_runtime_paths
from tests.support.composable_graph_memory import GRAPH_TEXT, composed_graph_config, matrix_identity
from tests.support.composable_graph_memory import graph_search as graph_search  # noqa: PLC0414 - pytest fixture
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import AsyncMock

    from mindroom.llm.provider import ModelProvider

_QUERY = "Atlas observatory"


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
