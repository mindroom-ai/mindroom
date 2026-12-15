"""OpenRouter Chat Completions requests carry the Claude cache ladder only for Anthropic-routed models."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from mindroom.hooks.enrichment import render_transient_context, runtime_enrichment_message
from mindroom.llm.errors import WarmCacheUnavailableError
from mindroom.llm.messages import CONTEXT_GAUGE_KEY, Message, system_text
from mindroom.llm.provider import ModelRequest, RequestOverrides, ToolSpec, TurnCompleted, complete
from mindroom.providers.openai.chat import ChatAdapter
from tests.providers.openai_family_support import golden_provider

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.provider import PromptCacheTtl

_ONE_HOUR = {"type": "ephemeral", "ttl": "1h"}
_FIVE_MINUTES = {"type": "ephemeral"}
_SHARED = "Shared agent instructions."
_TOOLS = [
    ToolSpec(
        name="first",
        description="First.",
        parameters={"type": "object"},
        strict=None,
    ),
    ToolSpec(
        name="second",
        description="Second.",
        parameters={"type": "object"},
        strict=None,
    ),
]
_USAGE = {
    "prompt_tokens": 5000,
    "completion_tokens": 1,
    "total_tokens": 5001,
    "prompt_tokens_details": {"cached_tokens": 4000, "cache_write_tokens": 900},
}
_CHUNK = {"id": "gen-test", "object": "chat.completion.chunk", "created": 1, "model": "anthropic/claude-haiku-4.5"}
_STREAM = [
    {"data": {**_CHUNK, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}}]}},
    {"data": {**_CHUNK, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": _USAGE}},
    {"data": "[DONE]"},
]


async def _send(
    tmp_path: Path,
    messages: list[Message],
    *,
    tools: list[ToolSpec] | None = None,
    model_id: str = "anthropic/claude-haiku-4.5",
    overrides: RequestOverrides | None = None,
    **extra_kwargs: Any,  # noqa: ANN401
) -> tuple[dict[str, Any], TurnCompleted]:
    """Send one request through the OpenRouter route and return its wire body and finished turn."""
    reply = {"status": 200, "headers": {"content-type": "text/event-stream"}, "sse": _STREAM}
    model_config = {"provider": "openrouter", "id": model_id, "extra_kwargs": {"api_key": "test-key", **extra_kwargs}}
    tmp_path.mkdir(parents=True, exist_ok=True)
    built = golden_provider({"input": {"model_config": model_config}, "response_raw": reply}, tmp_path)
    request = ModelRequest(
        messages=messages,
        tools=tools or (),
        overrides=overrides or RequestOverrides(),
    )
    events = [event async for event in built.provider.stream(request)]
    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    return json.loads(built.requests[-1].content), completed


def _lookup(call_id: str) -> tuple[Message, Message]:
    return (
        Message(
            role="assistant",
            content="",
            tool_calls=[{"id": call_id, "type": "function", "function": {"name": "first", "arguments": "{}"}}],
        ),
        Message(role="tool", content="Lookup result.", tool_call_id=call_id),
    )


def _conversation(day: str = "Monday") -> list[Message]:
    return [
        Message(role="system", content=_SHARED),
        Message(role="system", content=f"Current day: {day}."),
        Message(role="user", content="Look something up."),
        *_lookup("call_1"),
        Message(role="assistant", content="Found it."),
        Message(role="user", content="Summarize it."),
    ]


def _markers(payload: object) -> list[dict[str, Any]]:
    """Collect every cache_control marker anywhere in one request body."""
    if isinstance(payload, dict):
        found = [payload["cache_control"]] if "cache_control" in payload else []
        return found + [marker for value in payload.values() for marker in _markers(value)]
    if isinstance(payload, list):
        return [marker for item in payload for marker in _markers(item)]
    return []


@pytest.mark.asyncio
async def test_an_anthropic_route_gets_the_claude_ladder(tmp_path: Path) -> None:
    """The stable system prompt, the two newest message parts, and the last tool carry one TTL within the limit.

    The Chat wire sends the system prompt as one message, its stable and turn parts as separate text parts.
    """
    payload, _ = await _send(tmp_path, _conversation(), tools=_TOOLS)

    messages = payload["messages"]
    assert messages[0]["content"] == [
        {"type": "text", "text": _SHARED, "cache_control": _ONE_HOUR},
        {"type": "text", "text": "Current day: Monday."},
    ]
    assert messages[-1]["content"] == [{"type": "text", "text": "Summarize it.", "cache_control": _ONE_HOUR}]
    assert messages[-2]["content"] == [{"type": "text", "text": "Found it.", "cache_control": _ONE_HOUR}]
    # Unmarked messages use the same text-part form as marked ones.
    assert messages[1]["content"] == [{"type": "text", "text": "Look something up."}]
    assert messages[3]["content"] == [{"type": "text", "text": "Lookup result."}]
    assert "cache_control" not in payload["tools"][0]
    assert payload["tools"][1]["cache_control"] == _ONE_HOUR
    assert _markers(payload) == [_ONE_HOUR] * 4


@pytest.mark.asyncio
async def test_an_agent_without_instructions_still_caches_its_conversation_and_tools(tmp_path: Path) -> None:
    """With no system prompt, the two newest message parts and the last tool still take the markers."""
    conversation = [message for message in _conversation() if message.role != "system"]

    payload, _ = await _send(tmp_path, conversation, tools=_TOOLS)

    messages = payload["messages"]
    assert messages[0] == {"role": "user", "content": [{"type": "text", "text": "Look something up."}]}
    assert messages[-2]["content"] == [{"type": "text", "text": "Found it.", "cache_control": _ONE_HOUR}]
    assert messages[-1]["content"] == [{"type": "text", "text": "Summarize it.", "cache_control": _ONE_HOUR}]
    assert payload["tools"][1]["cache_control"] == _ONE_HOUR
    assert _markers(payload) == [_ONE_HOUR] * 3


@pytest.mark.asyncio
async def test_a_tool_loop_request_extends_the_previous_boundary(tmp_path: Path) -> None:
    """A tool result takes the newest rung so the next loop iteration reads the previous prefix."""
    payload, _ = await _send(tmp_path, _conversation()[:5])

    assert payload["messages"][3] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": [{"type": "text", "text": "Lookup result.", "cache_control": _ONE_HOUR}],
    }
    assert payload["messages"][1]["content"] == [
        {"type": "text", "text": "Look something up.", "cache_control": _ONE_HOUR},
    ]
    assert "cache_control" not in json.dumps(payload["messages"][2])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "override", "ladder"),
    [
        ("anthropic/claude-fable-5.2", None, True),
        ("openrouter/auto", "~anthropic/claude-sonnet-latest", False),
        ("anthropic/claude-fable-5.2", "deepseek/deepseek-v4.1-flash-1017", True),
    ],
    ids=["claude", "claude-override", "configured-claude-ladder"],
)
async def test_openrouter_claude_keeps_a_meter_outside_the_tool_breakpoint(
    tmp_path: Path,
    model_id: str,
    override: str | None,
    ladder: bool,
) -> None:
    """Only the result takes the breakpoint, and toggling caching does not move the meter into the tool result."""
    extra_kwargs: dict[str, Any] = {"api_key": "test-key"}
    if override is not None:
        extra_kwargs["extra_body"] = {"model": override}
    model_config = {"provider": "openrouter", "id": model_id, "extra_kwargs": extra_kwargs}
    reply = {"status": 200, "headers": {"content-type": "text/event-stream"}, "sse": _STREAM}
    built = golden_provider({"input": {"model_config": model_config}, "response_raw": reply}, tmp_path)
    adapter = built.adapter
    assert isinstance(adapter, ChatAdapter)
    meter = runtime_enrichment_message(CONTEXT_GAUGE_KEY, "[meter] ctx ~2k | step 4", event="notice")
    prefix = [Message(role="system", content=_SHARED), Message(role="user", content="Look something up.")]
    request = ModelRequest(messages=[*prefix, *_lookup("call_1"), meter])
    uncached = replace(request, overrides=RequestOverrides(prompt_cache=False))

    for attempt, marked in ((request, ladder), (uncached, False)):
        await complete(adapter, attempt)
        payload = json.loads(built.requests[-1].content)
        assert payload["messages"][-2:] == [
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [{"type": "text", "text": "Lookup result.", "cache_control": _ONE_HOUR}]
                if marked
                else "Lookup result.",
            },
            {"role": "user", "content": [{"type": "text", "text": meter.content}] if marked else meter.content},
        ]
        assert adapter.takes_system_update(attempt) is marked
    assert (adapter.context_key(request) != adapter.context_key(uncached)) is ladder
    for start in (0, 2):
        assert adapter.request_tokens(request, start=start) == adapter.request_tokens(uncached, start=start)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("authored", "marker"),
    [("request_params", _ONE_HOUR), ("extra_body", _ONE_HOUR), ("request_params", _FIVE_MINUTES)],
    ids=["request-params", "extra-body", "five-minute"],
)
async def test_an_authored_tool_marker_turns_the_automatic_markers_off(
    tmp_path: Path,
    authored: str,
    marker: dict[str, str],
) -> None:
    """Authored markers stay alone, so automatic 1h markers never exceed the limit or follow a 5m marker."""
    tools = [{"type": "function", "function": {"name": "first", "parameters": {"type": "object"}}}]
    tools[0]["cache_control"] = marker
    messages = _conversation()

    payload, _ = await _send(
        tmp_path,
        messages,
        tools=_TOOLS,
        overrides=RequestOverrides(prompt_cache_ttl="5m"),
        **{authored: {"tools": deepcopy(tools)}},
    )

    assert _markers(payload) == [marker]
    assert payload["messages"][0]["content"] == system_text(messages)


@pytest.mark.asyncio
async def test_a_schema_property_named_cache_control_does_not_disable_the_ladder(tmp_path: Path) -> None:
    """The tool schema and cache marker are independent fields of the actual Chat request."""
    properties = {"cache_control": {"type": "string"}}
    tool = replace(_TOOLS[0], parameters={"type": "object", "properties": properties})

    body, _ = await _send(tmp_path, _conversation(), tools=[tool])

    assert body["tools"][0]["function"]["parameters"]["properties"] == properties
    assert body["tools"][0]["cache_control"] == _ONE_HOUR
    assert body["messages"][0]["content"][0]["cache_control"] == _ONE_HOUR
    assert body["messages"][-1]["content"][0]["cache_control"] == _ONE_HOUR


@pytest.mark.asyncio
async def test_requests_send_markers_and_a_request_can_opt_out(tmp_path: Path) -> None:
    """Requests get the ladder, and a request without prompt caching sends none."""
    marked, _ = await _send(tmp_path, _conversation(), tools=_TOOLS)
    unmarked, _ = await _send(
        tmp_path / "opted-out",
        _conversation(),
        tools=_TOOLS,
        overrides=RequestOverrides(prompt_cache=False, prompt_cache_ttl="5m"),
    )

    assert _markers(marked) == [_ONE_HOUR] * 4
    assert _markers(unmarked) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("extended", "ttl", "marker"), [(True, "5m", _FIVE_MINUTES), (False, "1h", _ONE_HOUR)])
async def test_a_write_ttl_override_changes_all_automatic_markers(
    tmp_path: Path,
    extended: bool,
    ttl: PromptCacheTtl,
    marker: dict[str, str],
) -> None:
    """The system, tools and message markers all use the request TTL instead of the configured one."""
    body, _ = await _send(
        tmp_path,
        _conversation(),
        tools=_TOOLS,
        overrides=RequestOverrides(prompt_cache_ttl=ttl),
        extended_cache_time=extended,
    )
    assert _markers(body) == [marker] * 4


@pytest.mark.asyncio
async def test_the_stable_prompt_is_independent_of_the_turn_context(tmp_path: Path) -> None:
    """Changing the date leaves the marked stable system part byte-identical."""
    first, _ = await _send(tmp_path / "monday", _conversation("Monday"))
    second, _ = await _send(tmp_path / "tuesday", _conversation("Tuesday"))

    assert first["messages"][0]["content"][0] == second["messages"][0]["content"][0]
    assert first["messages"][0]["content"][1] != second["messages"][0]["content"][1]


@pytest.mark.asyncio
async def test_transient_context_after_the_prompt_takes_no_marker(tmp_path: Path) -> None:
    """Transient context never takes a breakpoint.

    A request that adds a transient block of its own, such as a participation decision, then keeps the breakpoint of
    the reply that follows, which Claude routes merge into the same user message, so the reply reads its cache.
    """
    transient = render_transient_context(["Current memory."])
    messages = [
        Message(role="system", content=_SHARED),
        Message(role="user", content="Durable prompt."),
        Message(role="user", content=transient),
    ]

    payload, _ = await _send(tmp_path, messages)

    assert payload["messages"][1:] == [
        {"role": "user", "content": [{"type": "text", "text": "Durable prompt.", "cache_control": _ONE_HOUR}]},
        {"role": "user", "content": [{"type": "text", "text": transient}]},
    ]


@pytest.mark.asyncio
async def test_moving_markers_preserves_the_prefix_with_consecutive_user_messages(tmp_path: Path) -> None:
    """The prompt keeps its wire form across a tool loop and into the next turn."""
    prefix = [Message(role="system", content=_SHARED), Message(role="user", content="Current message.")]
    first = [
        *prefix,
        Message(role="user", content=render_transient_context(["Current memory."]), is_turn_context=True),
    ]
    second = [*first, *_lookup("call_1")]
    third = [*second, *_lookup("call_2")]
    fourth = [
        # A message-limited history replays the conversation without the previous transient context.
        *(message for message in third if not message.is_turn_context),
        Message(role="assistant", content="Reply."),
        Message(role="user", content="Next message."),
        Message(role="user", content=render_transient_context(["Updated memory."]), is_turn_context=True),
    ]
    requests = [
        (await _send(tmp_path / f"r{index}", messages, tools=_TOOLS))[0]["messages"]
        for index, messages in enumerate((first, second, third, fourth), start=1)
    ]
    assert [_markers(messages[1]) for messages in requests] == [[_ONE_HOUR], [_ONE_HOUR], [], []]
    for messages in requests:
        for message in messages:
            if isinstance(content := message.get("content"), list):
                for part in content:
                    part.pop("cache_control", None)

    r1, r2, r3, r4 = requests
    assert json.dumps(r2[: len(r1)]) == json.dumps(r1), "R2 must extend R1"
    assert json.dumps(r3[: len(r2)]) == json.dumps(r2), "R3 must extend R2"
    assert json.dumps(r4[: len(prefix)]) == json.dumps(r3[: len(prefix)])


@pytest.mark.asyncio
async def test_multimodal_user_content_marks_its_text_part(tmp_path: Path) -> None:
    """Image parts stay unmarked while the newest text part in the message takes the rung."""
    content = [
        {"type": "text", "text": "Describe this."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]
    messages = [Message(role="system", content=_SHARED), Message(role="user", content=deepcopy(content))]

    payload, _ = await _send(tmp_path, messages)

    assert payload["messages"][1]["content"] == [
        {"type": "text", "text": "Describe this.", "cache_control": _ONE_HOUR},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]
    assert messages[1].content == content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_id",
    ["deepseek/deepseek-v4.1-flash", "openai/gpt-6-astra", "z-ai/glm-5.3", "google/gemini-3.8-flash"],
)
async def test_other_model_families_keep_the_plain_request(tmp_path: Path, model_id: str) -> None:
    """Implicitly cached upstreams keep the plain request format."""
    messages = _conversation()

    payload, _ = await _send(tmp_path, messages, tools=_TOOLS, model_id=model_id)

    assert _markers(payload) == []
    assert payload["messages"][0]["content"] == system_text(messages)


@pytest.mark.asyncio
async def test_the_ladder_follows_the_cache_settings(tmp_path: Path) -> None:
    """``cache_system_prompt: false`` sends no markers and ``extended_cache_time: false`` the 5-minute lifetime."""
    disabled, _ = await _send(tmp_path / "disabled", _conversation(), tools=_TOOLS, cache_system_prompt=False)
    short, _ = await _send(
        tmp_path / "short",
        _conversation(),
        tools=_TOOLS,
        model_id="~anthropic/claude-sonnet-latest",
        extended_cache_time=False,
    )

    assert _markers(disabled) == []
    assert _markers(short) == [_FIVE_MINUTES] * 4


@pytest.mark.asyncio
async def test_history_and_tool_definitions_are_not_mutated(tmp_path: Path) -> None:
    """Markers are added to request copies, never to stored messages or reusable tool definitions."""
    messages = _conversation()
    snapshot = [message.to_dict() for message in messages]
    tools = list(_TOOLS)

    await _send(tmp_path, messages, tools=tools)

    assert [message.to_dict() for message in messages] == snapshot
    assert tools == _TOOLS


@pytest.mark.asyncio
async def test_cache_reads_and_writes_reach_the_usage(tmp_path: Path) -> None:
    """OpenRouter's cached and cache-write prompt tokens become MindRoom's cache usage."""
    _, completed = await _send(tmp_path, _conversation())

    assert (
        completed.message.metrics.tokens.cache_read_tokens,
        completed.message.metrics.tokens.cache_write_tokens,
    ) == (4000, 900)


@pytest.mark.asyncio
async def test_caching_needs_no_configuration(tmp_path: Path) -> None:
    """An OpenRouter Claude model caches with the one-hour lifetime unless its config opts out."""
    payload, _ = await _send(tmp_path, [Message(role="system", content=_SHARED), Message(role="user", content="Hi")])

    assert _markers(payload) == [_ONE_HOUR, _ONE_HOUR]


@pytest.mark.asyncio
async def test_tool_schema_cache_control_property_preserves_automatic_markers(tmp_path: Path) -> None:
    """A tool argument named cache_control must not disable warm-only requests or their automatic ladder."""
    schema = {"type": "object", "properties": {"cache_control": {"type": "string"}}}
    tool = ToolSpec(name="lookup", description="Look up a record.", parameters=schema, strict=None)
    payload, _ = await _send(tmp_path, _conversation(), tools=[tool], overrides=RequestOverrides(warm_cache_only=True))
    assert payload["tools"][0]["function"]["parameters"] == schema
    assert payload["tools"][0]["cache_control"] == _ONE_HOUR


@pytest.mark.asyncio
async def test_prewarm_keeps_the_openrouter_prefix_and_changes_only_output_controls(tmp_path: Path) -> None:
    """The non-streaming request preserves the exact Claude prefix, even with a tool call in history."""
    messages = _conversation()
    settings = {
        "request_params": {
            "max_tokens": 400,
            "extra_body": {"stream": True, "max_completion_tokens": 800, "provider": {"only": ["anthropic"]}},
        },
    }
    model_id = "~anthropic/claude-haiku-4.5"
    regular, _ = await _send(tmp_path / "normal", messages, tools=_TOOLS, model_id=model_id, **settings)
    root = tmp_path / "prewarm"
    root.mkdir()
    model_config = {"provider": "openrouter", "id": model_id, "extra_kwargs": {"api_key": "test-key", **settings}}
    reply = {
        "status": 200,
        "headers": {"content-type": "application/json"},
        "json": {
            **_CHUNK,
            "model": model_id,
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": None}, "finish_reason": "length"}],
            "usage": {**_USAGE, "completion_tokens": 0, "total_tokens": 5000},
        },
    }
    built = golden_provider({"input": {"model_config": model_config}, "response_raw": reply}, root)
    assert built.adapter.capabilities.prompt_cache_prewarm
    request = ModelRequest(messages=messages, tools=_TOOLS, prewarm=True)
    events = [event async for event in built.adapter.stream(request)]
    assert isinstance(completed := events[-1], TurnCompleted)
    assert (completed.stop_reason, completed.message.metrics.tokens.cache_read_tokens) == ("output_limit", 4000)
    assert len(built.requests) == 1
    for key in ("max_completion_tokens", "stream_options"):
        regular.pop(key, None)
    assert json.loads(built.requests[0].content) == {**regular, "max_tokens": 0, "stream": False}


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ({"cache_control": _ONE_HOUR}, "authored_cache_markers"),
        ({"thinking": {"type": "enabled", "budget_tokens": 2048}}, "prewarm_unsupported"),
    ],
)
@pytest.mark.asyncio
async def test_openrouter_prewarm_rejects_incompatible_authored_body(
    tmp_path: Path,
    body: dict[str, Any],
    reason: str,
) -> None:
    """Reject incompatible raw overrides before sending any HTTP request."""
    model_config = {
        "provider": "openrouter",
        "id": "anthropic/claude-haiku-4.5",
        "extra_kwargs": {
            "api_key": "test-key",
            "request_params": {"extra_body": {"provider": {"only": ["anthropic"]}, **body}},
        },
    }
    reply = {"status": 200, "headers": {"content-type": "text/event-stream"}, "sse": _STREAM}
    built = golden_provider({"input": {"model_config": model_config}, "response_raw": reply}, tmp_path)
    assert not built.adapter.capabilities.prompt_cache_prewarm
    request = ModelRequest(messages=_conversation(), prewarm=True)
    with pytest.raises(WarmCacheUnavailableError, match=reason):
        _ = [event async for event in built.adapter.stream(request)]
    assert not built.requests
