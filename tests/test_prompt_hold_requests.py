"""The whole requests a conversation that holds its system prompt sends, as Claude receives them."""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import httpx2
import pytest

from mindroom.ai import ai_response
from mindroom.approval.receipt_readers import approval_receipt_context
from mindroom.config.agent import AgentPrivateConfig
from mindroom.config.models import ModelConfig, ToolConfigEntry
from mindroom.history.request_size import RequestSize, RequestSizer
from mindroom.history.summary_fork import compaction_fork_request
from mindroom.history.summary_message import is_compaction_summary
from mindroom.hooks.types import EnrichmentItem
from mindroom.llm.media import Audio, Image
from mindroom.llm.messages import Message, system_text
from mindroom.llm.provider import Capabilities, ModelRequest, ToolSpec, TurnCompleted, complete
from mindroom.llm.request_identity import request_prefixes
from mindroom.media_inputs import MediaInputs
from mindroom.native_compaction import AFTER_CHECKPOINT_KEY, after_checkpoint_state
from mindroom.participation.gate import ParticipationGate
from mindroom.prompts import INLINE_MEDIA_FALLBACK_PROMPT
from mindroom.providers import registry as provider_registry
from mindroom.providers.pipeline import compose, prompt_hold
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.response_runner import _paused_with_committed_presentation
from mindroom.response_turn import ResponsePausedForApproval
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, agent_workspace_root_path
from tests.approval_continuation_helpers import RECEIPT_CALLS
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call, usage
from tests.fakes.summary_model import formatted_summary, summary_model
from tests.history_helpers import _make_config, compact_runs
from tests.providers.anthropic_family_support import (
    claude_message,
    claude_turn,
    native_settings,
    provider_for,
    route_provider,
    sse_reply,
)
from tests.providers.golden_support import Wire, httpx2_transport, pipeline_provider, sse_response
from tests.providers.openai_family_support import openai_family_adapter
from tests.runtime_fixture_helpers import bind_runtime_paths
from tests.support.turn_mocks import install_model_providers, make_turn_context
from tests.test_agent_turn_runtime import _Reply, _respond, probe  # noqa: F401 - ``probe`` is a fixture
from tests.test_agent_turn_runtime import _reply as _scripted_reply
from tests.test_approval_turn_continuation import (
    _add,
    _approve_add,
    _CheckedModel,
    _identity,
    _usage_config,
)
from tests.test_media_delivery import image_bytes

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelProvider, StreamEvent
    from mindroom.response_turn import PausedAttempt, ResponseTurnContext
    from tests.providers.golden_support import SentRequest

_DIRECT = ("anthropic", "vertexai_claude", "bedrock_claude")
_DIRECT_OPUS = "claude-opus-5-6"
_CACHE = {"cache_system_prompt": True, "extended_cache_time": True}
_THINKING = {"type": "thinking", "thinking": "Weather first.", "signature": "c2lnbmVk"}
_OPUS = "anthropic/claude-opus-5.6"
_HAIKU = "anthropic/claude-haiku-5.5"
_HEADER = "MindRoom system prompt update."
_AMBER = "- End every reply with AMBER."
_VIOLET = "- End every reply with VIOLET."
_GREEN = "- End every reply with GREEN."
_MARKED_TOOL = {
    "type": "function",
    "function": {"name": "sample", "parameters": {"type": "object"}},
    "cache_control": {"type": "ephemeral"},
}
_SIGNED = {"type": "reasoning.text", "text": "Weather first.", "signature": "c2lnbmVk", "format": "anthropic-claude-v1"}


def _chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return {"id": "gen-1", "object": "chat.completion.chunk", "created": 1, "model": _OPUS, "choices": [choice]}


def _reply(delta: dict[str, Any], finish: str = "stop") -> httpx.Response:
    usage = {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}
    final = {**_chunk({}, finish), "usage": usage}
    return sse_response([_chunk({"role": "assistant", **delta}), final, "[DONE]"])


def _answer(text: str = "ok") -> httpx.Response:
    return _reply({"content": text})


def _call(call_id: str = "call_1") -> httpx.Response:
    """A reply that reasons, signed, and asks the calculator to add two and three."""
    function = {"name": "add", "arguments": json.dumps({"a": 2, "b": 3})}
    call = {"index": 0, "id": call_id, "type": "function", "function": function}
    return _reply({"content": "", "reasoning_details": [_SIGNED], "tool_calls": [call]}, "tool_calls")


def _plain(value: Any) -> Any:  # noqa: ANN401 - any JSON value
    """Strip only the cache markers, which move with the conversation's end, preserving the wire shape."""
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {key: _plain(item) for key, item in value.items() if key != "cache_control"}


def _updates(body: dict[str, Any]) -> list[tuple[int, str]]:
    """Return the index and text of each system message a request sends inside its conversation."""
    return [
        (index, message["content"])
        for index, message in enumerate(body["messages"])
        if index and message["role"] in {"system", "developer"}
    ]


def _extends(later: dict[str, Any], earlier: dict[str, Any], reply: dict[str, Any]) -> list[dict[str, Any]]:
    """Check that ``later`` is ``earlier`` byte for byte plus its ``reply`` and new messages, and return those."""
    assert {key: item for key, item in _plain(later).items() if key != "messages"} == {
        key: item for key, item in _plain(earlier).items() if key != "messages"
    }
    before = _plain(earlier["messages"])
    after = _plain(later["messages"])
    assert json.dumps(after[: len(before)]) == json.dumps(before)
    assert after[len(before)] == reply
    return after[len(before) + 1 :]


@dataclass
class _Conversation:
    """One conversation of the test agent on a model behind a real provider adapter, whose requests ``wire`` records."""

    config: Config
    runtime_paths: RuntimePaths
    wire: Wire
    session_id: str = "session-1"
    sent: int = 0
    turn_context: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def start(
        cls,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *replies: httpx.Response,
        model_id: str = _OPUS,
        provider: str = "openrouter",
    ) -> _Conversation:
        """Start a conversation whose agent inlines its workspace's ``AGENTS.md`` and may use a calculator."""
        extra = {"api_key": "test-key"}
        if provider in (*_DIRECT, "openrouter"):
            extra.update(_CACHE)
        model = ModelConfig(provider=provider, id=model_id, extra_kwargs=extra, context_window=200_000)
        config, runtime_paths = _make_config(tmp_path, models={"default": model})
        config.agents["test_agent"].tools = ["calculator"]
        config.agents["test_agent"].context_files = ["AGENTS.md"]
        config.memory.backend = "file"
        conversation = cls(config, runtime_paths, Wire(*(replies or (_default_answer(provider),))))
        conversation.write_rules(_AMBER)
        conversation.memory.write_text("# Memory\nFact one.\n", encoding="utf-8")
        conversation.install(monkeypatch)
        return conversation

    def install(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        observe: Callable[[ModelProvider, ModelRequest], AsyncIterator[StreamEvent]] | None = None,
    ) -> None:
        """Build the conversation's model as the registry does, with its HTTP traffic answered by the wire."""

        def build(config: Config, _paths: object, model_name: str = "default", **_kwargs: object) -> ModelProvider:
            model = config.models[model_name].model_dump(exclude_none=True)
            root = Path(tempfile.mkdtemp(dir=self.runtime_paths.storage_root))
            adapter = (
                provider_for(model, root, httpx2.AsyncClient(transport=httpx2_transport(self.respond)))
                if model["provider"] in _DIRECT
                else openai_family_adapter(model, root, self.respond)
            )
            provider = pipeline_provider(adapter)
            return provider if observe is None else WrappedProvider(provider, observe)

        monkeypatch.setattr(provider_registry, "build_model_provider", build)

    def respond(self, request: httpx.Request) -> httpx.Response:
        """Answer with the next scripted reply, or ``ok`` once they ran out."""
        if len(self.wire.replies) == 1:
            self.wire.replies.append(_default_answer(self.config.models["default"].provider))
        return self.wire.respond(request)

    @property
    def workspace(self) -> Path:
        root = agent_workspace_root_path(self.runtime_paths.storage_root, "test_agent")
        root.mkdir(parents=True, exist_ok=True)
        return root

    @property
    def memory(self) -> Path:
        return self.workspace / "MEMORY.md"

    @property
    def hold(self) -> Path:
        [hold] = self.runtime_paths.storage_root.rglob("prompt_holds/*.json")
        return hold

    def write_rules(self, *rules: str) -> None:
        """Write the agent's ``AGENTS.md``: a reply section holding ``rules`` and a section that never changes."""
        text = "# Helper\n\n## Replies\n" + "\n".join(rules) + "\n\n## Tools\n- Prefer the calculator.\n"
        (self.workspace / "AGENTS.md").write_text(text, encoding="utf-8")

    def idle(self, seconds: float) -> None:
        """Move the last request that sent the held prompt ``seconds`` into the past."""
        os.utime(self.hold, (time.time() - seconds,) * 2)

    async def turn(self, prompt: str, **context: Any) -> list[dict[str, Any]]:  # noqa: ANN401
        """Run one reply and return the bodies of the requests it sent."""
        ctx = replace(make_turn_context("test_agent", session_id=self.session_id), prompt=prompt)
        await ai_response(replace(ctx, **{**self.turn_context, **context}), self.runtime_paths, self.config)
        bodies = [json.loads(request.content) for request in self.wire.requests[self.sent :]]
        self.sent = len(self.wire.requests)
        return bodies


def _takes_updates(_request: ModelRequest) -> bool:
    return True


@pytest.mark.asyncio
@pytest.mark.parametrize("route_change", ["provider", "routing key"])
async def test_a_warm_hold_does_not_carry_across_routes(tmp_path: Path, route_change: str) -> None:
    """Keep the same model ID and tools but change the destination of the prompt cache."""
    model = ScriptedModel([answer("ok"), answer("ok")], capabilities=Capabilities(system_updates=_takes_updates))
    hold = tmp_path / "hold.json"
    first = ModelRequest(
        messages=(Message(role="system", content="First system prompt"), Message(role="user", content="First")),
        prompt_hold=hold,
    )
    reply = [event async for event in prompt_hold.prompt_hold_stream(model, first)][-1]
    assert isinstance(reply, TurnCompleted)
    if route_change == "provider":
        model.identity = replace(model.identity, provider="Different provider")
    else:
        model.model_params["prompt_cache_key"] = "different routing key"
    second = replace(
        first,
        messages=(
            Message(role="system", content="Updated system prompt"),
            first.messages[1],
            reply.message,
            Message(role="user", content="Second"),
        ),
    )
    async for _event in prompt_hold.prompt_hold_stream(model, second):
        pass
    assert model.requests[-1].messages == second.messages


def _assistant(text: str = "ok") -> dict[str, Any]:
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def _system_texts(body: dict[str, Any]) -> list[str]:
    return [part["text"] for part in (body["system"] if "system" in body else body["messages"][0]["content"])]


def _default_answer(provider: str) -> httpx.Response:
    return sse_reply(_assistant()["content"]) if provider in _DIRECT else _answer()


@pytest.mark.asyncio
@pytest.mark.parametrize("full_turn", [False, True], ids=["batch drop", "combined limit"])
async def test_viewed_pictures_extend_a_warm_hold_until_one_batch_is_dropped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    full_turn: bool,
) -> None:
    """Keep the prompt update anchored after a viewed picture until the next batch drop."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    conversation.config.agents["test_agent"].tools = ["attachments"]
    (conversation.workspace / "diagram.png").write_bytes(image_bytes())

    async def view(index: int, pictures: int = 1) -> list[dict[str, Any]]:
        function = {"name": "view_file", "arguments": json.dumps({"path": "diagram.png"})}
        call = {"index": 0, "type": "function", "function": function}
        conversation.wire.replies = [
            *(
                _reply({"tool_calls": [{**call, "id": f"view-{index}-{slot}"}]}, "tool_calls")
                for slot in range(pictures)
            ),
            _answer(),
        ]
        return await conversation.turn(f"Look at diagram {index}.")

    def count_pictures(body: dict[str, Any]) -> int:
        return json.dumps(body["messages"]).count("data:image/png;base64,")

    if full_turn:
        # Eighteen earlier views fold to the history limit of eight.
        await view(1, pictures=9)
        await view(2, pictures=9)
        requests = await view(3, pictures=12)
        assert [count_pictures(body) for body in requests] == list(range(8, 21))
        return

    _, last = await view(1)
    assert count_pictures(last) == 1
    conversation.write_rules(_VIOLET)
    for index in range(2, 9):
        first, final = await view(index)
        _extends(first, last, _assistant())
        assert len(_updates(final)) == 1
        assert count_pictures(final) == index
        last = final

    _, ninth = await view(9)
    assert count_pictures(ninth) == 9
    # The ninth view is first included in the fold when the next turn replays it.
    replayed, tenth = await view(10)
    assert count_pictures(replayed) == 4
    assert json.dumps(replayed["messages"]).count("omitted from replay") == 5
    assert count_pictures(tenth) == 5
    [next_turn] = await conversation.turn("Describe what you can still see.")
    _extends(next_turn, tenth, _assistant())


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "model_id"), [("anthropic", _DIRECT_OPUS), ("openrouter", "example/listener")])
@pytest.mark.parametrize("file_disappears", [False, True])
async def test_voice_replay_extends_the_last_request_and_keeps_its_usage_anchor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model_id: str,
    file_disappears: bool,
) -> None:
    """The first request can hear the clip; later requests agree on what they send and size."""
    claude = provider == "anthropic"
    arguments = {"action": "add", "a": 2, "b": 3}
    tool_use = {"type": "tool_use", "id": "call_1", "name": "calculate", "input": arguments}
    chat_call = {
        "index": 0,
        "type": "function",
        "id": "call_1",
        "function": {"name": "calculate", "arguments": json.dumps(arguments)},
    }
    call = (
        sse_reply([tool_use], stop_reason="tool_use") if claude else _reply({"tool_calls": [chat_call]}, "tool_calls")
    )
    conversation = _Conversation.start(tmp_path, monkeypatch, call, provider=provider, model_id=model_id)
    seen = _observe_last_request(conversation, monkeypatch)
    wav = b"RIFF....WAVE"
    path = tmp_path / "voice.wav"
    path.write_bytes(wav)
    clip = Audio(filepath=str(path), format="wav") if file_disappears else Audio(content=wav, format="wav")

    initial, final = await conversation.turn("What is my voice note asking?", media=MediaInputs(audio=(clip,)))
    marker = "[Inline media unavailable for this model]" if claude else "[Earlier inline audio omitted]"
    assert ("input_audio" in json.dumps(initial)) is not claude
    assert (marker in json.dumps(initial)) is claude
    assert marker in json.dumps(final)
    assert "input_audio" not in json.dumps(final)
    hold = conversation.hold.read_bytes() if claude else None
    if not claude:
        first_model, first_answered = seen[0]
        first_request = replace(first_answered, messages=first_answered.messages[:-1])
        different = replace(clip, filepath=None, content=b"RIFF different WAVE")
        changed = replace(
            first_request,
            messages=[
                replace(message, audio=[different]) if message.audio else message for message in first_request.messages
            ],
        )
        assert request_prefixes(first_model, first_request)[-1] != request_prefixes(first_model, changed)[-1]
    if file_disappears:
        path.unlink()
    [replayed] = await conversation.turn("Now explain your answer.")
    if claude:
        assert _plain(replayed["system"]) == _plain(final["system"])
        assert conversation.hold.read_bytes() == hold
    _extends(replayed, final, _assistant() if claude else {"role": "assistant", "content": "ok"})
    model, answered = seen[-1]
    request = replace(answered, messages=answered.messages[:-1])
    assert any(message.audio for message in request.messages if message.from_history)
    anchor = RequestSizer(model, provider).size(request).anchor_index
    assert anchor == len(seen[-2][1].messages) - 1
    larger = replace(
        request,
        messages=[
            replace(message, audio=[Audio(id=clip.id, content=wav * 1024, format="wav")]) if message.audio else message
            for message in request.messages
        ],
    )
    assert model.request_tokens(request) == model.request_tokens(larger)


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "model_id"), [("openrouter", _OPUS), ("anthropic", _DIRECT_OPUS)])
async def test_an_edited_file_reaches_a_warm_conversation_as_one_system_message_after_its_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model_id: str,
) -> None:
    """The request after an edit repeats the one before it byte for byte and adds one system message in place."""
    conversation = _Conversation.start(tmp_path, monkeypatch, provider=provider, model_id=model_id)
    [first] = await conversation.turn("First question")
    assert _AMBER in _system_texts(first)[0]
    assert _updates(first) == []

    conversation.write_rules(_VIOLET, "- Stay brief.")
    [second] = await conversation.turn("Second question")
    added = _extends(second, first, _assistant())
    assert [message["role"] for message in added] == ["user", "system"]
    assert "Second question" in added[0]["content"][0]["text"]
    [(index, update)] = _updates(second)
    assert index == len(second["messages"]) - 1
    assert update.splitlines()[1:] == [
        "Change the system prompt as this diff shows:",
        "```diff",
        " ",
        " ## Replies",
        f"-{_AMBER}",
        f"+{_VIOLET}",
        "+- Stay brief.",
        " ",
        " ## Tools",
        "```",
    ]
    # The cache ladder marks the held prompt and the newest input, never the update.
    system = second["system"] if "system" in second else second["messages"][0]["content"]
    assert system[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    if provider == "anthropic":
        assert json.dumps(second["system"]) == json.dumps(first["system"])
        assert second["messages"][index] == {"role": "system", "content": update}
    assert "cache_control" in second["messages"][index - 1]["content"][0]

    # A turn without an edit tells nothing new, and the update stays where it was sent.
    [third] = await conversation.turn("Third question")
    assert [message["role"] for message in _extends(third, second, _assistant())] == ["user"]
    assert _updates(third) == [(index, update)]


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "model_id"), [("openrouter", _OPUS), ("anthropic", _DIRECT_OPUS)])
async def test_an_update_never_moves_within_a_tool_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model_id: str,
) -> None:
    """Each request of the loop extends the one before it, signed reasoning included, around the update's one place."""

    def call(call_id: str) -> httpx.Response:
        if provider == "openrouter":
            return _call(call_id)
        tool_use = {"type": "tool_use", "id": call_id, "name": "add", "input": {"a": 2, "b": 3}}
        return sse_reply([_THINKING, tool_use], stop_reason="tool_use")

    final = sse_reply(_assistant("5")["content"]) if provider == "anthropic" else _answer("5")
    conversation = _Conversation.start(
        tmp_path,
        monkeypatch,
        _default_answer(provider),
        call("call_1"),
        call("call_2"),
        final,
        provider=provider,
        model_id=model_id,
    )
    [first] = await conversation.turn("First question")
    conversation.write_rules(_VIOLET)
    opening, after_one, after_two = await conversation.turn("Add two and three, twice.")

    [(index, update)] = _updates(opening)
    assert index == len(opening["messages"]) - 1
    _extends(opening, first, _assistant())
    for later, earlier, call_id in ((after_one, opening, "call_1"), (after_two, after_one, "call_2")):
        called = later["messages"][len(earlier["messages"])]
        [result] = _extends(later, earlier, _plain(called))
        if provider == "anthropic":
            assert called["content"][0] == _THINKING
            assert called["content"][1]["id"] == call_id
            assert (result["role"], result["content"][0]["tool_use_id"]) == ("user", call_id)
        else:
            assert called["reasoning_details"] == [_SIGNED]
            assert (result["role"], result["tool_call_id"]) == ("tool", call_id)
        assert _updates(later) == [(index, update)]

    # The next turn replays the loop with the update in place and adds none.
    [next_turn] = await conversation.turn("Third question")
    assert [message["role"] for message in _extends(next_turn, after_two, _assistant("5"))] == ["user"]
    assert _updates(next_turn) == [(index, update)]


def _hold_request(path: Path) -> ModelRequest:
    return ModelRequest(
        messages=(Message(role="system", content=_AMBER), Message(role="user", content="First")),
        prompt_hold=path / "hold.json",
    )


def _next_prompt(request: ModelRequest, answer: Message, *, prompt: str, rule: str | None = None) -> ModelRequest:
    system, *history = request.messages
    if rule is not None:
        system = replace(system, content=rule)
    return replace(request, messages=(system, *history, answer, Message(role="user", content=prompt)))


@pytest.mark.asyncio
@pytest.mark.parametrize("blocks", [[], [_THINKING]], ids=["empty", "thinking-only"])
@pytest.mark.parametrize("next_rule", [None, _GREEN], ids=["unchanged", "edited"])
async def test_claude_merges_user_turns_around_an_update_when_the_answer_does_not_replay(
    tmp_path: Path,
    blocks: list[dict[str, Any]],
    next_rule: str | None,
) -> None:
    """The two user turns merge before the updates when no replayed assistant turn separates them."""
    okay = _default_answer("anthropic")
    wire = Wire(okay, sse_reply(blocks), okay)
    model = pipeline_provider(route_provider("anthropic", tmp_path, wire, id=_DIRECT_OPUS, extra_kwargs=_CACHE))
    first = _hold_request(tmp_path)
    if blocks:
        first = replace(first, overrides=replace(first.overrides, omit_thinking_setting=True))
    reply = await claude_turn(model, first)
    edited = _next_prompt(first, reply.message, prompt="Second", rule=_VIOLET)
    missing = await claude_turn(model, edited)
    [update] = _updates(wire.body())
    await claude_turn(model, _next_prompt(edited, missing.message, prompt="Third", rule=next_rule))
    body = wire.body()
    assert _system_texts(body) == [_AMBER]
    assert [turn["role"] for turn in body["messages"]] == ["user", "assistant", "user", "system"] + ["system"] * bool(
        next_rule,
    )
    assert [block["text"] for block in body["messages"][2]["content"]] == ["Second", "Third"]
    assert _updates(body)[0] == update
    if next_rule is not None:
        assert f"+{next_rule}" in _updates(body)[-1][1].splitlines()


@pytest.mark.asyncio
async def test_claude_uses_the_held_prefix_for_on_demand_compaction_then_restarts_at_the_checkpoint(
    tmp_path: Path,
) -> None:
    """A checkpoint replaces the held prompt; later updates depend only on its replayed tail."""
    signed = {
        "type": "compaction",
        "content": "Earlier decisions.",
        "signature": "signed",
        "encrypted_content": "opaque",
    }
    okay = _default_answer("anthropic")
    wire = Wire(okay, okay, okay, httpx.Response(200, json=claude_message([signed], stop_reason="compaction")), okay)
    adapter = route_provider("anthropic", tmp_path, wire, id=_DIRECT_OPUS, extra_kwargs=_CACHE)
    model = pipeline_provider(adapter)
    native = native_settings(adapter)
    assert native is not None
    first = replace(_hold_request(tmp_path), native_compaction=native)
    reply = await claude_turn(model, first)
    edited = _next_prompt(first, reply.message, prompt="Second", rule=_VIOLET)
    answer = await claude_turn(model, edited)
    held = wire.body()
    assert len(_updates(held)) == 1
    assert model.request_tokens(edited) > model.request_tokens(replace(edited, prompt_hold=None))

    fork = _next_prompt(edited, answer.message, prompt="Summarize")
    fork = replace(fork, overrides=replace(fork.overrides, prompt_cache_ttl="5m"))
    await claude_turn(model, compaction_fork_request(fork, warm_only=False))
    assert _updates(wire.body()) == _updates(held)
    assert wire.body()["system"][0]["cache_control"] == {"type": "ephemeral"}

    before_checkpoint = replace(edited, messages=(*edited.messages, answer.message), compact_on_demand=True)
    compacted = await claude_turn(model, compaction_fork_request(before_checkpoint, warm_only=False))
    assert wire.body()["system"] == held["system"]
    assert _updates(wire.body()) == _updates(held)
    assert compacted.message.meta.native_compaction is not None
    checkpoint = after_checkpoint_state(native.route, "verified-basis", [signed])
    anchor = replace(
        answer.message,
        provider_data={**(answer.message.provider_data or {}), AFTER_CHECKPOINT_KEY: checkpoint},
    )
    after_checkpoint = _next_prompt(edited, anchor, prompt="Third")
    reply = await claude_turn(model, after_checkpoint)
    replayed = wire.body()
    assert _system_texts(replayed) == [_VIOLET]
    assert _updates(replayed) == []
    assert replayed["messages"][0]["content"] == [signed]

    changed = _next_prompt(after_checkpoint, reply.message, prompt="Fourth", rule=_GREEN)
    reply = await claude_turn(model, changed)
    updated = wire.body()
    [(_index, update)] = _updates(updated)
    assert f"+{_GREEN}" in update.splitlines()

    following = _next_prompt(changed, reply.message, prompt="Fifth")
    system, older_user, *tail = following.messages
    older_edit = replace(older_user, content="An edit to the question already covered by the checkpoint.")
    await claude_turn(model, replace(following, messages=(system, older_edit, *tail)))
    latest = wire.body()
    assert json.dumps(latest["system"]) == json.dumps(updated["system"])
    assert _updates(latest) == _updates(updated)
    assert [turn["role"] for turn in _extends(latest, updated, _assistant())] == ["user"]


def _extra_body(**body: Any) -> dict[str, Any]:  # noqa: ANN401 - any wire values
    return {"request_params": {"extra_body": body}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "model_id", "overrides", "eligible"),
    [
        ("anthropic", "claude-haiku-5-5", {}, False),
        ("vertexai_claude", _DIRECT_OPUS, {}, False),
        ("bedrock_claude", _DIRECT_OPUS, {}, False),
        ("anthropic", _DIRECT_OPUS, {"client_params": {"base_url": "https://gateway.example"}}, False),
        ("anthropic", _DIRECT_OPUS, {"extended_cache_time": False}, False),
        ("anthropic", _DIRECT_OPUS, _extra_body(system="Operator prompt"), False),
        ("anthropic", _DIRECT_OPUS, _extra_body(messages=[{"role": "user", "content": "Raw"}]), False),
        ("anthropic", _DIRECT_OPUS, _extra_body(cache_control={"type": "ephemeral", "ttl": "1h"}), False),
        (
            "anthropic",
            _DIRECT_OPUS,
            _extra_body(
                tools=[
                    {
                        "name": "add",
                        "input_schema": {"type": "object"},
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    },
                ],
            ),
            True,
        ),
        ("anthropic", _DIRECT_OPUS, _extra_body(model="claude-haiku-5-5"), False),
        ("anthropic", "claude-haiku-5-5", _extra_body(model="claude-opus-5-5"), True),
        ("anthropic", "claude-sonnet-5-6", {}, False),
    ],
)
async def test_claude_only_holds_a_prompt_for_an_eligible_wire_route(
    tmp_path: Path,
    route: str,
    model_id: str,
    overrides: dict[str, Any],
    eligible: bool,
) -> None:
    """Route and authored options are checked against the request the SDK actually sends."""
    wire = Wire(_default_answer(route))
    adapter = route_provider(route, tmp_path, wire, id=model_id, extra_kwargs={**_CACHE, **overrides})
    model = pipeline_provider(adapter)
    first = _hold_request(tmp_path)
    answer = await claude_turn(model, first)
    await claude_turn(model, _next_prompt(first, answer.message, prompt="Second", rule=_VIOLET))
    assert bool(_updates(wire.body())) is eligible
    assert (tmp_path / "hold.json").exists() is eligible
    if eligible:
        assert wire.body()["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


@pytest.mark.asyncio
async def test_each_change_is_told_once_as_a_whole_and_a_revert_withdraws_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A to B to C and back to A: every update turns the held prompt into the current one, under one held prompt."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    bodies = await conversation.turn("Question A")
    for rule in (_VIOLET, _GREEN, _AMBER):
        conversation.write_rules(rule)
        bodies += await conversation.turn(f"Question after {rule}")
    amber, violet, green, back = bodies

    for earlier, later in ((amber, violet), (violet, green), (green, back)):
        assert [message["role"] for message in _extends(later, earlier, _assistant())] == ["user", "system"]
    assert _system_texts(back) == _system_texts(amber)
    told = [text for _index, text in _updates(back)]
    assert [(_AMBER in text, _VIOLET in text, _GREEN in text) for text in told] == [
        (True, True, False),
        # The third prompt is told against the held one, not against the second.
        (True, False, True),
        (False, False, False),
    ]
    assert "withdrawn" in told[2]

    # The withdrawal is told once too.
    [after] = await conversation.turn("Question after the revert")
    assert _updates(after) == _updates(back)


@pytest.mark.asyncio
async def test_a_turn_that_failed_before_storing_its_update_is_followed_by_one_that_sends_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The update is anchored after the failed turn's question, which replays, so it stays there and is told once."""
    refused = httpx.Response(400, json={"error": {"message": "refused", "code": 400}})
    conversation = _Conversation.start(tmp_path, monkeypatch, _answer(), refused, _answer())
    [first] = await conversation.turn("First question")
    # Past the warm bound but not the cold bound: even writing a pending update must leave the timestamp alone.
    conversation.idle(3500)
    old_mtime = conversation.hold.stat().st_mtime
    conversation.write_rules(_VIOLET)
    [failed] = await conversation.turn("Second question")
    assert conversation.hold.stat().st_mtime == old_mtime
    [third] = await conversation.turn("Third question")
    assert conversation.hold.stat().st_mtime > old_mtime

    # The failed turn replays as its question and a note that it failed, around the update it was sent with.
    added = _extends(third, first, _assistant())
    assert [message["role"] for message in added] == ["user", "system", "assistant", "user"]
    assert "Second question" in added[0]["content"][0]["text"]
    assert "Third question" in added[3]["content"][0]["text"]
    assert _updates(third) == _updates(failed)
    assert len(_updates(third)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["idle", "oversized"])
async def test_a_change_no_update_may_tell_sends_the_current_prompt_without_one(
    change: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An idle cache or a rewritten file takes the prompt as it is now."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    [first] = await conversation.turn("First question")

    rules = [f"- Rule {number}: {'x' * 40}" for number in range(250)] if change == "oversized" else [_VIOLET]
    conversation.write_rules(*rules)
    if change == "idle":
        conversation.idle(2 * 3600)
    [second] = await conversation.turn("Second question")

    assert _updates(second) == []
    assert _HEADER not in json.dumps(second)
    assert _AMBER not in json.dumps(second)
    assert _system_texts(second) != _system_texts(first)
    # The conversation holds the new prompt from here on, and tells its next change.
    conversation.write_rules(*rules, _GREEN)
    [third] = await conversation.turn("Third question")
    assert [message["role"] for message in _extends(third, second, _assistant())] == ["user", "system"]
    assert f"+{_GREEN}" in _updates(third)[0][1].splitlines()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["memory", "enrichment"])
async def test_a_changed_memory_or_turn_context_is_told_in_the_same_update_as_an_edited_file(
    change: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every leading system message is held alike, so a forgotten memory stays quoted in the update while it lasts."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    conversation.memory.write_text("# Memory\nFact one.\nThe door code is 4711.\n", encoding="utf-8")
    [first] = await conversation.turn("First question")
    assert "4711" in _system_texts(first)[1]

    conversation.write_rules(_VIOLET)
    context: dict[str, Any] = {}
    if change == "memory":
        conversation.memory.write_text("# Memory\nFact one.\n", encoding="utf-8")
    else:
        context["system_enrichment_items"] = (EnrichmentItem(key="worktree", text="Work in /tmp/tree."),)
    [second] = await conversation.turn("Second question", **context)

    assert [message["role"] for message in _extends(second, first, _assistant())] == ["user", "system"]
    [(_index, update)] = _updates(second)
    told = update.splitlines()
    assert {f"-{_AMBER}", f"+{_VIOLET}"} <= set(told)
    changed = "-The door code is 4711." if change == "memory" else "+Work in /tmp/tree."
    assert any(line.startswith(changed[0]) and changed[1:] in line for line in told)


@pytest.mark.asyncio
async def test_an_update_of_the_prompt_before_a_new_one_is_never_sent_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stored update corrects the prompt it was written for, so no request of a later prompt sends it."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    await conversation.turn("First question")
    conversation.write_rules(_VIOLET)
    [second] = await conversation.turn("Second question")
    conversation.write_rules(_GREEN)
    conversation.idle(2 * 3600)
    [third] = await conversation.turn("Third question")

    assert len(_updates(second)) == 1
    assert _GREEN in _system_texts(third)[0]
    assert _updates(third) == []
    assert _HEADER not in json.dumps(third)
    assert _VIOLET not in json.dumps(third)
    [fourth] = await conversation.turn("Fourth question")
    assert [message["role"] for message in _extends(fourth, third, _assistant())] == ["user"]


@pytest.mark.asyncio
async def test_a_restart_sends_the_held_prompt_and_its_update_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The held prompt is a file and what was told is stored history, so a new process continues the same requests."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    await conversation.turn("First question")
    conversation.write_rules(_VIOLET)
    [second] = await conversation.turn("Second question")

    restarted = _Conversation(conversation.config, conversation.runtime_paths, Wire(_answer()))
    restarted.install(monkeypatch)
    [third] = await restarted.turn("Third question")
    assert [message["role"] for message in _extends(third, second, _assistant())] == ["user"]
    assert _updates(third) == _updates(second)


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "model_id"), [("openrouter", _HAIKU), ("openai", "test-model")])
async def test_a_route_not_proven_to_take_updates_sends_the_current_prompt(
    provider: str,
    model_id: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Any other model or route would send the operator's text as the user's, so a change costs its cache as before."""
    conversation = _Conversation.start(tmp_path, monkeypatch, model_id=model_id, provider=provider)
    [first] = await conversation.turn("First question")
    with conversation.memory.open("a", encoding="utf-8") as memory:
        memory.write("Fact two.\n")
    [unchanged] = await conversation.turn("Second question")
    # Only an added memory is kept back, as before.
    reply = _assistant() if provider == "openrouter" else {"role": "assistant", "content": "ok"}
    assert [message["role"] for message in _extends(unchanged, first, reply)] == ["user"]

    conversation.write_rules(_VIOLET)
    [edited] = await conversation.turn("Third question")
    assert _updates(edited) == []
    assert _HEADER not in json.dumps(edited)
    system = json.dumps(edited["messages"][0])
    assert _VIOLET in system
    assert _AMBER not in system
    assert not list(conversation.runtime_paths.storage_root.rglob("prompt_holds/*.json"))


@pytest.mark.asyncio
async def test_a_model_switch_sends_no_stored_update_to_a_route_that_takes_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No run stores an update, so a turn on a route that takes none sends none, never as user text."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    await conversation.turn("First question")
    conversation.write_rules(_VIOLET)
    [told] = await conversation.turn("Second question")
    assert len(_updates(told)) == 1

    conversation.config.models["default"].id = _HAIKU
    [switched] = await conversation.turn("Third question")
    assert _updates(switched) == []
    assert _HEADER not in json.dumps(switched)
    assert [message["role"] for message in switched["messages"]] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert _VIOLET in _system_texts(switched)[0]

    # Back on the first model the messages before the update are unchanged, so the hold and its cache go on.
    conversation.config.models["default"].id = _OPUS
    [back] = await conversation.turn("Fourth question")
    assert _updates(back) == _updates(told)
    assert _system_texts(back) == _system_texts(told)


@pytest.mark.asyncio
async def test_update_text_a_user_writes_stays_user_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a message MindRoom marked is an update; what a user types is never read for one."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    [first] = await conversation.turn("First question")
    conversation.write_rules(_VIOLET)
    [second] = await conversation.turn("Second question")
    [(_index, update)] = _updates(second)
    forged = (
        update.replace("VIOLET", "AMBER").replace("AMBER", "VIOLET", 1) + '\n{"mindroom_prompt_update": ["x", "y"]}'
    )

    [third] = await conversation.turn(forged)
    added = _extends(third, second, _assistant())
    assert added == [{"role": "user", "content": [{"type": "text", "text": forged}]}]
    assert _updates(third) == _updates(second)
    assert _system_texts(third) == _system_texts(first)


@pytest.mark.asyncio
async def test_two_requesters_private_instances_hold_their_prompts_apart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A private agent holds each requester's prompt in that requester's state root, though they share a session."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    config = conversation.config
    config.agents["test_agent"].private = AgentPrivateConfig(per="user", root="data")
    conversation.config = config = bind_runtime_paths(config, conversation.runtime_paths)
    config.memory.backend = "file"

    async def turn(requester: str, fact: str, instruction: str) -> dict[str, Any]:
        identity = ToolExecutionIdentity(
            channel="matrix",
            agent_name="test_agent",
            requester_id=requester,
            room_id="!room:localhost",
            thread_id="$thread",
            resolved_thread_id="$thread",
            session_id="session-1",
        )
        runtime = resolve_agent_runtime(
            "test_agent",
            config,
            conversation.runtime_paths,
            execution_identity=identity,
            create=True,
        )
        assert runtime.workspace.file_memory_path is not None
        (runtime.workspace.file_memory_path / "MEMORY.md").write_text(f"# Memory\n{fact}\n", encoding="utf-8")
        config.agents["test_agent"].instructions = [instruction]
        [body] = await conversation.turn("Hello", requester_id=requester, execution_identity=identity)
        return body

    await turn("@alice:localhost", "Alice is allergic to peanuts.", "Answer in English.")
    alice = await turn("@alice:localhost", "Alice is allergic to peanuts.", "Answer in Dutch.")
    [(_index, update)] = _updates(alice)
    lines = update.splitlines()
    assert ("-- Answer in English." in lines, "+- Answer in Dutch." in lines) == (True, True)
    assert "-- Answer in Dutch." not in lines

    bob = await turn("@bob:localhost", "Bob collects stamps.", "Answer in Dutch.")
    assert "Bob collects stamps." in _system_texts(bob)[1]
    assert _updates(bob) == []
    assert "Alice" not in json.dumps(bob)
    assert "Answer in English." not in json.dumps(bob)
    holds = sorted(conversation.runtime_paths.storage_root.rglob("prompt_holds/*.json"))
    assert len({hold.parent for hold in holds}) == len(holds) == 2
    assert sum("Alice" in hold.read_text(encoding="utf-8") for hold in holds) == 1


@pytest.mark.asyncio
async def test_a_hold_that_cannot_be_written_sends_the_current_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request whose hold cannot be stored is sent as it was built."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    await conversation.turn("First question")
    conversation.write_rules(_VIOLET)
    [edited] = await conversation.turn("Second question")
    assert len(_updates(edited)) == 1

    monkeypatch.setattr(prompt_hold, "write_text_atomic", _refuse)
    conversation.idle(2 * 3600)
    conversation.write_rules(_GREEN)
    [fresh] = await conversation.turn("Third question")
    assert _GREEN in _system_texts(fresh)[0]
    assert _updates(fresh) == []
    assert _VIOLET not in json.dumps(fresh)


def _refuse(*_args: object, **_kwargs: object) -> None:
    raise PermissionError


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [
        {"base_url": "https://unverified-gateway.example/v1"},
        {"client_params": {"base_url": "https://unverified-gateway.example/v1"}},
        {"models": ["openai/gpt-5.4"]},
        {"extra_body": {"models": ["openai/gpt-5.4"]}},
        {"extra_body": {"provider": {"order": ["google-vertex"]}}},
        {"request_params": {"extra_body": {"route": "fallback"}}},
        {"request_params": {"model": "openai/gpt-5.4"}},
        # Without the hour-long cache the hold was measured with, there is no warm prefix an update would keep.
        {"cache_system_prompt": False},
        {"extended_cache_time": False},
        # An authored marker turns the automatic hour-long markers off, wherever the settings put it.
        {"extra_body": {"tools": [_MARKED_TOOL]}},
        {"request_params": {"tools": [{**_MARKED_TOOL, "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}},
        {
            "request_params": {
                "extra_body": {"tools": [{**_MARKED_TOOL, "cache_control": {"type": "ephemeral", "ttl": "1h"}}]},
            },
        },
    ],
)
async def test_a_route_that_may_reach_another_endpoint_or_model_is_sent_the_current_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: dict[str, Any],
) -> None:
    """Only requests that surely reach a proven model at OpenRouter's own endpoint are sent a system prompt update."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    conversation.config.models["default"].extra_kwargs.update(extra)
    await conversation.turn("First question")
    conversation.write_rules(_VIOLET)
    [edited] = await conversation.turn("Second question")
    assert _updates(edited) == []
    assert _HEADER not in json.dumps(edited)
    assert _VIOLET in json.dumps(edited["messages"][0])
    assert _AMBER not in json.dumps(edited)


@pytest.mark.asyncio
@pytest.mark.parametrize("location", [None, "message", "schema"])
async def test_only_a_wire_breakpoint_disables_the_hour_hold(
    tmp_path: Path,
    location: str | None,
) -> None:
    """Only an authored wire marker bypasses the hold; a tool schema property still sends a cached update."""
    wire = Wire(_answer())
    extra = {"api_key": "test-key", "cache_system_prompt": True, "extended_cache_time": True}
    model = pipeline_provider(
        openai_family_adapter({"provider": "openrouter", "id": _OPUS, "extra_kwargs": extra}, tmp_path, wire.respond),
    )
    expired = {"type": "text", "text": "First question", "cache_control": {"type": "ephemeral", "ttl": "5m"}}
    question = Message(role="user", content=[expired] if location == "message" else "First question")
    schema = {"type": "object", "properties": {"cache_control": {"type": "string"}}}
    tools = (ToolSpec(name="lookup", description=None, parameters=schema, strict=None),) if location == "schema" else ()
    hold = prompt_hold.prompt_hold_path(tmp_path / "sessions" / "agent.db", "session-1")

    def request(rules: str, *messages: Message) -> ModelRequest:
        system = Message(role="system", content=f"# Helper\n\n## Replies\n{rules}")
        return ModelRequest(messages=(system, *messages), tools=tools, prompt_hold=hold)

    await complete(model, request(_AMBER, question))
    later = (question, Message(role="assistant", content="ok"), Message(role="user", content="Second question"))
    await complete(model, request(_VIOLET, *later))
    edited = wire.body()
    if location != "message":
        ((_, update),) = _updates(edited)
        assert _VIOLET in update
        assert _AMBER in json.dumps(edited["messages"][0])
        assert edited["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert hold.exists()
        return
    assert _HEADER not in json.dumps(edited)
    assert _VIOLET in json.dumps(edited["messages"][0])
    assert _AMBER not in json.dumps(edited)
    assert not hold.parent.exists()


@pytest.mark.asyncio
async def test_a_missing_local_image_on_a_held_route_is_sized_and_sent_with_the_fallback_note(tmp_path: Path) -> None:
    """Whether a request caches its prompt never reads its attachments, whose fallback belongs to the send.

    So an image whose file is gone is sized and sent with the missing-media note, as on a request without a hold.
    """
    extra = {"api_key": "test-key", "cache_system_prompt": True, "extended_cache_time": True}
    image = Image(filepath=str(tmp_path / "missing.png"))
    messages = (Message(role="system", content="Be brief."), Message(role="user", content="Look", images=[image]))
    hold = prompt_hold.prompt_hold_path(tmp_path / "sessions" / "agent.db", "session-1")
    results = []
    for path in (hold, None):
        wire = Wire(_answer())
        root = tmp_path / ("held" if path else "plain")
        root.mkdir()
        adapter = openai_family_adapter(
            {"provider": "openrouter", "id": _OPUS, "extra_kwargs": extra},
            root,
            wire.respond,
        )
        model = pipeline_provider(adapter)
        request = ModelRequest(messages=messages, prompt_hold=path)
        size = model.request_tokens(request)
        turn = await complete(model, request)
        [sent] = wire.requests
        results.append((size, turn.content, json.loads(sent.content)))
    held, plain = results
    assert held == plain
    assert held[1] == "ok"
    assert any(
        INLINE_MEDIA_FALLBACK_PROMPT in part["text"]
        for part in held[2]["messages"][-1]["content"]
        if part.get("type") == "text"
    )
    assert hold.exists()


@pytest.mark.asyncio
async def test_a_memory_file_inlined_in_the_role_is_told_as_an_update_like_any_other_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fact deleted from an inlined ``MEMORY.md`` keeps the cache: the update quotes it while the hold lasts."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    conversation.config.agents["test_agent"].context_files = ["AGENTS.md", "MEMORY.md"]
    # As with mem0: file memory would inline the file a second time, and a hunk naming no place once is not told.
    conversation.config.memory.backend = "none"
    fact = "Fact to forget: cedar 4711."
    conversation.memory.write_text(f"# Memory\nFact one.\n{fact}\n", encoding="utf-8")
    [first] = await conversation.turn("First question")
    assert fact in _system_texts(first)[0]

    conversation.memory.write_text("# Memory\nFact one.\n", encoding="utf-8")
    [deleted] = await conversation.turn("Second question")
    assert [message["role"] for message in _extends(deleted, first, _assistant())] == ["user", "system"]
    [(_index, update)] = _updates(deleted)
    assert f"-{fact}" in update.splitlines()


@pytest.mark.asyncio
async def test_an_edited_agents_md_beside_an_inlined_memory_file_is_told_as_an_update(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prompt that preloads ``MEMORY.md`` holds like any other, so an edited rule beside it keeps the cache."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    conversation.config.agents["test_agent"].context_files = ["AGENTS.md", "MEMORY.md"]
    [first] = await conversation.turn("First question")
    assert "Fact one." in _system_texts(first)[0]

    conversation.write_rules(_VIOLET)
    [second] = await conversation.turn("Second question")
    assert [message["role"] for message in _extends(second, first, _assistant())] == ["user", "system"]
    [(_index, update)] = _updates(second)
    assert {f"-{_AMBER}", f"+{_VIOLET}"} <= set(update.splitlines())


@pytest.mark.asyncio
async def test_an_update_follows_what_a_request_hook_adds_after_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A participation decision's prompt follows the turn's input, so the update follows it.

    Claude takes the update only as the last message before a reply. The reply's own request replaces that prompt
    with an approval receipt, so the messages before the update changed and it sends the current prompt, as main does.
    """
    decision = _answer('{"action":"respond","reason":"A direct question."}')
    conversation = _Conversation.start(tmp_path, monkeypatch, _answer(), decision, _answer(), _answer())
    [first] = await conversation.turn("First question")
    conversation.write_rules(_VIOLET)

    with approval_receipt_context(RECEIPT_CALLS, run_id="reader"):
        deciding, replying = await conversation.turn(
            "Second question",
            participation=ParticipationGate(),
            run_id="reader",
        )
    [(index, update)] = _updates(deciding)
    assert index == len(deciding["messages"]) - 1
    assert f"+{_VIOLET}" in update.splitlines()
    assert json.dumps(_plain(deciding["messages"][: len(first["messages"])])) == json.dumps(_plain(first["messages"]))
    assert "respond or stay_silent" in json.dumps(deciding["messages"][-2])
    assert "respond or stay_silent" not in json.dumps(replying)
    assert "call-receipt" in json.dumps(replying["messages"][-1])
    assert _updates(replying) == []
    assert _VIOLET in _system_texts(replying)[0]

    # The conversation holds the reply's prompt from there on, so the next turn extends that request.
    [third] = await conversation.turn("Third question")
    assert [message["role"] for message in _extends(third, replying, _assistant())] == ["user"]
    assert _updates(third) == []


def _held_reply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turns: list[Any], **settings: Any) -> _Reply:  # noqa: ANN401
    """Return a reply whose scripted model takes system prompt updates and records what the pipeline sends it."""
    reply = _scripted_reply(tmp_path, monkeypatch, turns, **settings)
    reply.model.capabilities = Capabilities(system_updates=_takes_updates)
    install_model_providers(monkeypatch, {"default": pipeline_provider(reply.model)})
    return reply


def _told(request: ModelRequest) -> list[str]:
    """Return the system prompt updates ``request`` holds."""
    return [str(message.content) for message in request.messages if message.meta.prompt_update]


@pytest.mark.asyncio
@pytest.mark.parametrize("folds", [False, True])
@pytest.mark.usefixtures("probe")
async def test_a_tool_loop_keeps_its_held_prompt_unless_a_fold_rewrites_what_precedes_its_update(
    folds: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fold that fails leaves the request as it was, so the warm prefix stays; one that commits sends main's request."""
    over_window = calls(tool_call("touch", "call_1", label="a"), metrics=usage(1_000_000, 1))
    turns = [answer("First."), over_window, answer("Done."), answer("Later.")]
    reply = _held_reply(tmp_path, monkeypatch, turns, context_window=4000)
    if folds:
        install_model_providers(monkeypatch, {"summary": summary_model(formatted_summary("SUMMARY"))})
    reply.config.agents["assistant"].instructions = ["Answer in English."]
    await _respond(reply)
    reply.config.agents["assistant"].instructions = ["Answer in Dutch."]
    await _respond(reply, prompt="Do the work", run_id="run-2")
    await _respond(reply, prompt="And now?", run_id="run-3")

    _first, opening, after_fold, next_turn = reply.model.requests
    assert "Answer in English." in system_text(opening.messages)
    [update] = _told(opening)
    assert "+- Answer in Dutch." in update.splitlines()
    assert any(is_compaction_summary(message) for message in after_fold.messages) == folds
    if not folds:
        for request in (after_fold, next_turn):
            assert system_text(request.messages) == system_text(opening.messages)
            assert _told(request) == [update]
        return
    # The fold replaced the messages before the update, so the request is the one main sends, and so is the next.
    for request in (after_fold, next_turn):
        assert "Answer in Dutch." in system_text(request.messages)
        assert "Answer in English." not in system_text(request.messages)
        assert _told(request) == []


# A scripted route that is sent an image's URL as it is, as OpenRouter's is.
_route = partial(Capabilities, url_media=frozenset({"image"}))


async def _paused_adding(
    ctx: ResponseTurnContext,
    paths: RuntimePaths,
    config: Config,
    *,
    image: bool,
) -> PausedAttempt:
    """Run the reply that pauses on its addition, asked with an ``image`` at a URL or without, and return the pause.

    No request identity covers an image at a URL, whose content may change unseen: its answer records none.
    """
    media = MediaInputs(images=(Image(url="https://images.example.invalid/diagram.png"),) if image else ())
    with pytest.raises(ResponsePausedForApproval) as raised:
        await ai_response(replace(ctx, media=media), paths, config)
    paused = _paused_with_committed_presentation(raised.value, show_tool_calls=False)
    stored = create_session_storage("general", config, paths, execution_identity=ctx.execution_identity).get_run(
        paused.run_id,
    )
    assert stored is not None
    assert (stored.messages[-1].meta.request_identity is not None) != image
    return paused


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "held",
        "compacted",
        "paused without a hold",
        "paused without a hold on an image at a URL",
        "paused on an image at a URL as the hold could not be touched",
    ],
)
async def test_an_approval_resumed_by_a_later_runner_reads_the_hold_and_never_writes_it(
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resume is sent the prompt and update its paused run was, so its signed reasoning follows the same prefix.

    So is every request of its tool loop, though the hold runs out inside it. After a compaction its messages no
    longer match the hold, so it is sent the prompt its run stored, as on main. So is a run that paused on its own
    prompt while its route held none, such as one with the hour-long cache off, or while its hold could not be
    stored, though the route holds one again when it resumes and the conversation's earlier hold still matches its
    messages. The paused call alone tells: one that records no request, as after an image at a URL whose content no
    identity covers, is not spoken for by the earlier answer that was sent the hold.
    """
    compacted, held, image = case == "compacted", case in ("held", "compacted"), "image" in case
    paths, config = _usage_config(tmp_path)
    config.agents["general"].tools.append(ToolConfigEntry(name="sleep"))
    # The paused reply runs without background tool jobs, which its tool definitions show: so do the turns before it.
    config.background_tool_jobs.enabled = False
    identity = _identity("held-session")
    turns = [
        answer("First."),
        answer("Second."),
        _add("approved", 10, 1),
        calls(tool_call("sleep", "call_2", seconds=0), metrics=usage(10, 1)),
        answer("Done."),
    ]
    model = _CheckedModel(turns, capabilities=_route(system_updates=_takes_updates))
    install_model_providers(monkeypatch, {"default": pipeline_provider(model)})
    ctx = replace(
        make_turn_context(
            "general",
            session_id=identity.session_id,
            room_id=identity.room_id,
            thread_id=identity.thread_id,
            requester_id=identity.requester_id,
        ),
        execution_identity=identity,
        show_tool_calls=False,
        supports_native_tool_approval=True,
    )
    config.agents["general"].instructions = ["Answer in English."]
    await ai_response(replace(ctx, prompt="Hello"), paths, config)
    config.agents["general"].instructions = ["Answer in Dutch."]
    await ai_response(replace(ctx, prompt="Hello again"), paths, config)
    model.capabilities = _route(system_updates=_takes_updates if held or "touched" in case else None)
    with monkeypatch.context() as pause:
        if "touched" in case:
            pause.setattr(prompt_hold, "advisory_file_lock", _refuse)
        paused = await _paused_adding(replace(ctx, prompt="Add them."), paths, config, image=image)
    model.capabilities = _route(system_updates=_takes_updates)
    pausing = model.requests[-1]
    assert ("Answer in English." in system_text(pausing.messages), len(_told(pausing))) == (held, int(held))
    if compacted:
        store = create_session_storage("general", config, paths, execution_identity=identity)
        session = store.load_session(identity.session_id)
        assert session is not None
        completed = [run.run_id for run in session.runs if run.status.value == "COMPLETED"]
        compact_runs(store, session, completed, "Earlier greetings.")

    [hold] = paths.storage_root.rglob("prompt_holds/*.json")
    os.utime(hold, (time.time() - 60,) * 2)
    before = hold.read_bytes()
    expired = time.time() - 2 * 3600
    stream = model.stream

    async def answered_as_the_hold_runs_out(request: ModelRequest) -> AsyncIterator[StreamEvent]:
        async for event in stream(request):
            yield event
        os.utime(hold, (expired, expired))

    monkeypatch.setattr(model, "stream", answered_as_the_hold_runs_out)
    await _approve_add(tmp_path, config, paths, identity, paused, "approved")
    resumed, after_multiplying = model.requests[-2:]
    assert resumed.prompt_hold is None
    assert (hold.read_bytes(), hold.stat().st_mtime) == (before, expired)
    if not held or compacted:
        for request in (resumed, after_multiplying):
            assert "Answer in Dutch." in system_text(request.messages)
            assert "Answer in English." not in system_text(request.messages)
            assert _told(request) == []
        return
    sent = len(pausing.messages)
    for request in (resumed, after_multiplying):
        assert system_text(request.messages) == system_text(pausing.messages)
        assert _told(request) == _told(pausing)
        assert [message.content for message in request.messages[:sent]] == [m.content for m in pausing.messages]
    assert [message.role for message in after_multiplying.messages[sent:]] == ["assistant", "tool", "assistant", "tool"]


@pytest.mark.asyncio
async def test_a_turn_sizes_its_request_with_the_update_before_it_sends_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """History preparation sizes through the same projection, so its budget counts the update the request will hold."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    await conversation.turn("First question")
    conversation.write_rules(_VIOLET)
    sized_before_sending: list[bool] = []

    def sized(inner: ModelProvider, request: ModelRequest) -> ModelRequest:
        projected = prompt_hold.held_request(inner, request)
        if len(conversation.wire.requests) == conversation.sent:
            sized_before_sending.append(bool(_told(projected)))
        return projected

    monkeypatch.setattr(compose, "held_request", sized)
    [second] = await conversation.turn("Second question")
    assert len(_updates(second)) == 1
    assert any(sized_before_sending)


@pytest.mark.asyncio
async def test_a_memory_file_with_headings_of_its_own_is_told_as_updates_like_any_other_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A heading inside an inlined ``MEMORY.md`` changes nothing: a fact added below it, then deleted, is told."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    conversation.config.agents["test_agent"].context_files = ["AGENTS.md", "MEMORY.md"]
    memory = "# Memory\nFact one.\n### /notes/archive\nArchive starts here.\n"
    fact = "Forget this fact: CEDAR."
    conversation.memory.write_text(memory, encoding="utf-8")
    [first] = await conversation.turn("First question")
    conversation.memory.write_text(f"{memory}{fact}\n", encoding="utf-8")
    [added] = await conversation.turn("Second question")
    assert [message["role"] for message in _extends(added, first, _assistant())] == ["user", "system"]
    assert f"+{fact}" in _updates(added)[0][1].splitlines()
    conversation.memory.write_text(memory, encoding="utf-8")
    [deleted] = await conversation.turn("Third question")
    assert [message["role"] for message in _extends(deleted, added, _assistant())] == ["user", "system"]
    assert "withdrawn" in _updates(deleted)[-1][1]


def _billed(prompt_tokens: int = 8500) -> httpx.Response:
    """Return an answer whose provider reports ``prompt_tokens`` for its request."""
    reported = {"prompt_tokens": prompt_tokens, "completion_tokens": 5, "total_tokens": prompt_tokens + 5}
    return sse_response(
        [_chunk({"role": "assistant", "content": "ok"}), {**_chunk({}, "stop"), "usage": reported}, "[DONE]"],
    )


def _observe_last_request(
    conversation: _Conversation,
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[ModelProvider, ModelRequest]]:
    """Capture the provider's request and the answer carrying its reported usage."""
    seen: list[tuple[ModelProvider, ModelRequest]] = []

    async def observe(inner: ModelProvider, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        async for event in inner.stream(request):
            if isinstance(event, TurnCompleted):
                seen.append((inner, replace(request, messages=(*request.messages, event.message))))
            yield event

    conversation.install(monkeypatch, observe=observe)
    return seen


def _next_size(model: ModelProvider, last: ModelRequest) -> tuple[RequestSize, int]:
    """Compare a following request's historical usage-based and model-estimated sizes."""
    following = (*last.messages, Message(role="user", content="Next question"))
    request = replace(last, messages=following)
    return RequestSizer(model, "openrouter").size(request), model.request_tokens(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("meanwhile", ["nothing", "the hold runs out", "another request starts it over"])
async def test_usage_reported_for_a_held_request_sizes_only_a_request_sent_the_same_prompt(
    meanwhile: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The answer records what its request was sent, though the hold is gone or changed when the answer arrives."""
    conversation = _Conversation.start(tmp_path, monkeypatch, _answer(), _billed())
    last_requests = _observe_last_request(conversation, monkeypatch)
    conversation.write_rules("- " + "keep an old copy of these rules. " * 130)
    await conversation.turn("First question")
    conversation.write_rules(_VIOLET)
    streamed: list[tuple[ModelProvider, ModelRequest]] = []

    async def observed(inner: ModelProvider, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        streamed.append((inner, request))
        async for event in prompt_hold.prompt_hold_stream(inner, request):
            yield event

    monkeypatch.setattr(compose, "prompt_hold_stream", observed)
    respond = conversation.respond

    def respond_while_the_hold_changes(request: httpx.Request) -> httpx.Response:
        if meanwhile == "the hold runs out":
            conversation.idle(2 * 3600)
        elif meanwhile == "another request starts it over":
            inner, sent = streamed[-1]
            system = tuple(message for message in sent.messages if message.role == "system")
            other = replace(sent, messages=(*system, Message(role="user", content="Another window.")))
            replaced, _ = prompt_hold._commit(inner, other)
            assert replaced.messages == other.messages
        return respond(request)

    monkeypatch.setattr(conversation, "respond", respond_while_the_hold_changes)
    [held] = await conversation.turn("Second question")
    assert len(_updates(held)) == 1
    size, estimate = _next_size(*last_requests[-1])
    if meanwhile == "nothing":
        # The next request is sent the long held prompt and its update again, which the reported usage counted.
        assert size.reported
        assert size.tokens > 8500
        return
    # It is sent the short current prompt, which usage reported for the long one does not size.
    assert not size.reported
    assert size.tokens == estimate < 8500


@pytest.mark.asyncio
async def test_usage_reported_for_a_request_sent_as_built_sizes_only_requests_sent_as_built(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request that extends an answer's request, both sent as built, is sized from the usage the answer reported."""
    conversation = _Conversation.start(tmp_path, monkeypatch, _billed(), _billed(7000), _billed())
    last_requests = _observe_last_request(conversation, monkeypatch)
    await conversation.turn("First question")
    size, estimate = _next_size(*last_requests[-1])
    assert size.reported
    assert size.tokens > 8500 > estimate

    # A request whose hold cannot be stored is sent as built, though the file tells an update. Once the file can be
    # stored again the next request is sent that update, so the last answer whose request was sent it sizes it.
    conversation.write_rules("- " + "a long rule replaces the short one. " * 130)
    [edited] = await conversation.turn("Second question")
    assert len(_updates(edited)) == 1
    with monkeypatch.context() as unwritable:
        unwritable.setattr(prompt_hold, "advisory_file_lock", _refuse)
        [fresh] = await conversation.turn("Third question")
    assert _updates(fresh) == []
    size, _estimate = _next_size(*last_requests[-1])
    assert size.reported
    assert 7000 < size.tokens < 8500


async def _summaries(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    question: str,
    provider: str = "openrouter",
) -> tuple[int, list[int]]:
    """Edit the prompt before each turn; return the folds attempted and the updates each reply was sent."""
    direct = provider == "anthropic"
    conversation = _Conversation.start(root, monkeypatch, provider=provider, model_id=_DIRECT_OPUS if direct else _OPUS)
    conversation.config.defaults.compaction.threshold_tokens = 22_000 if direct else 26_000
    folds: list[None] = []

    async def summarize(*_args: object, **_kwargs: object) -> str:
        folds.append(None)
        return "Short summary."

    def reported(request: SentRequest) -> httpx.Response:
        body = json.loads(request.content)
        # Approximate the actual wire input, including held updates, and report both cached and uncached tokens.
        tokens = len(json.dumps([body["system"], body["messages"], body.get("tools")])) // 3
        usage = {"input_tokens": tokens // 5, "cache_read_input_tokens": tokens - tokens // 5, "output_tokens": 5}
        if "compaction" in body:
            folds.append(None)
            signed = {
                "type": "compaction",
                "content": "Short summary.",
                "signature": "signed",
                "encrypted_content": "opaque",
            }
            return httpx.Response(200, json=claude_message([signed], stop_reason="compaction", usage=usage))
        return sse_reply(_assistant()["content"], usage=usage)

    # A fold sends one of these: a new XML request, or a fork of the prompt that the provider still has cached.
    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", summarize)
    monkeypatch.setattr("mindroom.history.summarizer.request_compaction_summary", summarize)
    if direct:
        conversation.wire.replies = [reported]
        monkeypatch.setattr(conversation, "respond", conversation.wire.respond)
    await conversation.turn("First question" + (" Explain this clearly." * 1_200 if direct else ""))
    if direct:
        assert "compact-2026-09-04" in conversation.wire.requests[-1].headers["anthropic-beta"]
    told: list[int] = []
    for revision in range(12):
        conversation.write_rules(f"- Revision {revision}." + " Remain accurate and concise." * 190)
        bodies = await conversation.turn(f"Question {revision}.{question}")
        told.append(len(_updates(bodies[-1])))
    return len(folds), told


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
async def test_a_prompt_edited_every_turn_folds_no_history_a_conversation_without_a_hold_keeps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    """Updates are sent again by every request; once they alone would fold the history, the hold starts over."""
    with monkeypatch.context() as unheld:
        unheld.setattr("mindroom.ai._with_prompt_hold", lambda _ctx, build, _scope: build)
        assert await _summaries(tmp_path / "unheld", monkeypatch, "", provider) == (0, [0] * 12)
    folds, told = await _summaries(tmp_path / "held", monkeypatch, "", provider)
    assert folds == 0
    # The edits accumulate updates until a turn sends the current prompt in their place.
    assert max(told) > (0 if provider == "anthropic" else 8), told
    assert 0 in told, told


@pytest.mark.asyncio
async def test_updates_alone_never_trim_history_the_current_prompt_replays_whole_without_compaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With compaction off the replay window still trims; updates must not push the oldest turns out of it."""
    conversation = _Conversation.start(tmp_path, monkeypatch)
    compaction = conversation.config.defaults.compaction
    compaction.enabled, compaction.replay_window_tokens, compaction.reserve_tokens = False, 16_000, 0

    def reported(request: httpx.Request) -> httpx.Response:
        """Answer reporting about the tokens the request's texts hold, as a provider counts what it was sent."""
        texts = json.dumps([message["content"] for message in json.loads(request.content)["messages"]])
        prompt = len(texts) // 4
        usage = {"prompt_tokens": prompt, "completion_tokens": 5, "total_tokens": prompt + 5}
        return sse_response([_chunk({"role": "assistant", "content": "ok"}), {**_chunk({}, "stop"), "usage": usage}])

    conversation.wire.replies = [reported]
    conversation.respond = conversation.wire.respond
    await conversation.turn("First question")
    bodies = []
    for revision in range(12):
        conversation.write_rules(f"- Revision {revision}." + " Remain accurate and concise." * 190)
        bodies += await conversation.turn(f"Question {revision}.")
    [follow_up] = await conversation.turn("Unedited question")
    for body in (*bodies, follow_up):
        assert "First question" in json.dumps(body)
    # Updates were told until the request they made outgrew the window, and then the current prompt was sent.
    told = [len(_updates(body)) for body in bodies]
    dropped = told.index(0)
    assert told[:dropped] == list(range(1, dropped + 1))
    assert f"Revision {dropped}." in _system_texts(bodies[dropped])[0]


@pytest.mark.asyncio
async def test_a_held_conversation_whose_history_outgrows_the_window_still_folds_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A history too long even under the current prompt alone is compacted, as without a hold."""
    folds, _told = await _summaries(tmp_path, monkeypatch, " Explain it in depth." * 800)
    assert folds >= 1
