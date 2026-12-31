"""Turn sources must not invalidate a conversation's provider prompt cache prefix."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from itertools import zip_longest
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom import dispatch_source
from mindroom.agent_modes import set_agent_mode
from mindroom.config.models import ToolConfigEntry
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_MESSAGE_ENRICH, EVENT_SYSTEM_ENRICH, EnrichmentItem
from mindroom.llm.media import Image
from mindroom.llm.messages import is_transient_context, system_text
from mindroom.llm.prompt_cache import FIXED_5M_PROMPT_CACHE
from mindroom.llm.provider import Capabilities
from mindroom.personal_status.store import new_status, save_status
from mindroom.response_sources import Owned
from mindroom.runtime_resolution import resolve_shared_agent_state_root
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.follow_ups import follow_up_envelope
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.tool_function import ToolValue
from mindroom.turn_origin import TurnIntent, classify_turn_origin
from tests.bot_helpers import _hook_plugin
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.minimal_agent_fixtures import agent_cli_api  # noqa: F401 - pytest fixture
from tests.response_runner_helpers import _noop_typing, _plain_request, _target
from tests.runtime_fixture_helpers import runtime_paths_for
from tests.scripted_agent_helpers import registered_toolkit
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_inputs import message_origin
from tests.support.turn_mocks import install_model_providers, patch_response_runner_module
from tests.test_reply_records_turns import _streaming_bot
from tests.test_system_enrich import _message_turn

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.hooks.context import MessageEnrichContext, SystemEnrichContext
    from mindroom.llm.provider import ModelRequest
    from mindroom.turn_origin import TurnOrigin

_USER = "@user:localhost"
_AGENT = "@mindroom_other:localhost"
_ROUTER = "@mindroom_router:localhost"
_SOURCE_KINDS = sorted(value for name, value in vars(dispatch_source).items() if name.endswith("_SOURCE_KIND"))


def _origins() -> dict[str, TurnOrigin]:
    def routed(*, handoff: bool) -> TurnOrigin:
        return classify_turn_origin(
            transport_sender_id=_ROUTER,
            requester_id=_USER,
            sender_entity_name="router",
            requester_entity_name=None,
            source_kind=dispatch_source.MESSAGE_SOURCE_KIND,
            original_sender=_USER if handoff else None,
            trusted_user_relay=handoff,
            routed=True,
        )

    origins = {
        "second-person": message_origin(sender_id="@bob:localhost"),
        "agent-for-person": message_origin(sender_id=_AGENT, sender_entity_name="other", requester_id=_USER),
        "agent-on-its-own": message_origin(sender_id=_AGENT, sender_entity_name="other", requester_entity_name="other"),
        "trusted-relay": message_origin(
            sender_id=_ROUTER,
            sender_entity_name="router",
            requester_id=_USER,
            original_sender=_USER,
            trusted_user_relay=True,
        ),
        "router-handoff": routed(handoff=True),
        "router-notice": routed(handoff=False),
    }
    for silent in (False, True):
        key = ConversationKey(
            recipient="general",
            room_id="!room:localhost",
            thread_id="$root",
            requester_id=_USER,
            silent=silent,
        )
        label = "quiet-job-follow-up" if silent else "job-follow-up"
        origins[label] = follow_up_envelope(
            key,
            follow_up_id=label,
            sender_id="@mindroom_general:localhost",
            prompt=label,
        ).origin
    for kind in _SOURCE_KINDS:
        if dispatch_source.is_automation_source_kind(kind):
            origins[kind] = message_origin(
                sender_id=_ROUTER,
                sender_entity_name="router",
                requester_id=_USER,
                source_kind=kind,
            )
        else:
            origins[kind] = message_origin(sender_id=_USER, source_kind=kind)
    return origins


def _first_change(previous: ModelRequest, current: ModelRequest) -> str | None:
    if json.dumps([asdict(tool) for tool in previous.tools]) != json.dumps([asdict(tool) for tool in current.tools]):
        old_names = {tool.name for tool in previous.tools}
        new_names = {tool.name for tool in current.tools}
        if old_names == new_names:
            return "tools (definition or order changed)"
        return f"tools (removed {sorted(old_names - new_names)}, added {sorted(new_names - old_names)})"
    for index, (old, new) in enumerate(zip_longest(previous.messages, current.messages)):
        if old is None:
            break  # Appending to the prior request is cache-safe.
        if new is None or json.dumps((old.role, old.content)) != json.dumps((new.role, new.content)):
            return (
                "system prompt" if old.role == "system" or (new and new.role == "system") else f"message index {index}"
            )
        if old.images != new.images:
            return f"images at message index {index}"
    return None


def _assert_hook_notes(requests: list[ModelRequest], notes: dict[str, str]) -> None:
    for index in (1, 2, 3):
        previous, current = requests[index - 1 : index + 1]
        appended = current.messages[len(previous.messages) :]
        note = notes.get(f"Message {index}")
        if note:
            [context] = [m for m in appended if note in m.get_content_string()]
            assert context.is_turn_context
            assert appended.index(context) > next(
                n for n, m in enumerate(appended) if f"Message {index}" in m.get_content_string()
            )
            assert sum(m.get_content_string().count(note) for m in current.messages) == 1
        else:
            assert all('key="changing_note"' not in m.get_content_string() for m in appended)


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("mode", ["agent", "team", "minimal"])
async def test_every_turn_extends_the_prompt_cache_prefix(  # noqa: C901, PLR0915 - one conversation and its prefix checks
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Run all source kinds and intents in one thread, each between two ordinary messages."""
    clock = Mock()
    start = datetime(2026, 12, 23, 23, 59, tzinfo=UTC)
    clock.now.side_effect = lambda tz: start.replace(tzinfo=tz)
    monkeypatch.setattr("mindroom.prompt_rendering.session_context.datetime", clock)
    origins = _origins()
    assert {origin.intent for origin in origins.values()} == set(TurnIntent)
    bot = await _streaming_bot(tmp_path)
    bot.config.agents[bot.agent_name].tools = [
        ToolConfigEntry(name=tool) for tool in ("matrix_message", "scheduler", "shell", "thread_tags", "delegate")
    ]
    paths = runtime_paths_for(bot.config)
    persist_entity_accounts(bot.config, paths)
    if mode == "minimal":
        state_root = resolve_shared_agent_state_root(bot.agent_name, paths)
        set_agent_mode(paths, state_root, bot.agent_name, _target(thread_id="$root").session_id, "minimal")
    count = len(origins)
    notes = {"Message 1": "First hook note", "Message 2": "Updated hook note"}

    @hook(EVENT_SYSTEM_ENRICH)
    async def add_note(ctx: SystemEnrichContext) -> EnrichmentItem | None:
        text = notes.get(ctx.envelope.body)
        return EnrichmentItem(key="changing_note", text=text, minimal_required=True) if text else None

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("notes", [add_note])])
    model = ScriptedModel(
        [answer(f"Answer {index}") for index in range(2 * count + 1)],
        capabilities=Capabilities(prompt_cache=FIXED_5M_PROMPT_CACHE),
    )
    install_model_providers(monkeypatch, {"default": model})
    runner = unwrap_extracted_collaborator(bot._response_runner)

    async def turn(index: int, origin: TurnOrigin, label: str = "message") -> None:
        event_id = f"$event{index}"
        request = _plain_request(_target(thread_id="$root", reply_to_event_id=event_id), source_event_id=event_id)
        prompt = f"Message {index}"
        request = replace(
            request,
            prompt=prompt,
            user_id=origin.requester_id,
            response_envelope=replace(request.response_envelope, body=prompt, origin=origin),
        )
        fate = (
            await runner.generate_team_response_helper(request, member_names=[bot.agent_name], team_mode="coordinate")
            if mode == "team"
            else await runner.generate_response(request)
        )
        assert fate == Owned(), f"turn {index}: {label}"
        assert len(model.requests) == index + 1, f"turn {index}: {label} did not send exactly one request"

    changes = []
    status_by_turn = {0: "Focusing", count // 2: "Back soon", count - 1: None}
    ordinary = origins[dispatch_source.MESSAGE_SOURCE_KIND]
    with patch_response_runner_module(
        should_use_streaming=AsyncMock(return_value=False),
        typing_indicator=_noop_typing,
    ):
        await turn(0, ordinary)
        if mode == "minimal":
            start += timedelta(minutes=2)
        assert any(tool.name == "bash" for tool in model.requests[0].tools) is (mode == "minimal")
        for number, (label, origin) in enumerate(origins.items()):
            index = 2 * number + 1
            await turn(index, origin, label)
            if number in status_by_turn:
                text = status_by_turn[number]
                status = new_status(text, timedelta(hours=1)) if text else None
                save_status(paths, _USER, status, by_agent=False)
            await turn(index + 1, ordinary)
            before, current, after = model.requests[-3:]
            entering = _first_change(before, current)
            leaving = _first_change(current, after)
            if entering or leaving:
                failing_turn = f"turn {index} ({label})" if entering else f"turn {index + 1} (message after {label})"
                changes.append(f"{failing_turn}: {entering or leaving}")

    assert not changes, "Prompt cache prefix changed:\n" + "\n".join(changes)
    _assert_hook_notes(model.requests, notes)
    if mode == "minimal":
        for request, day in zip(model.requests[:2], (23, 24), strict=True):
            date = f"December {day}, 2026"
            assert date not in system_text(request.messages)
            user, context = request.messages[-2:]
            assert "Current message:" in user.get_content_string()
            assert context.is_turn_context
            assert is_transient_context(context.content)
            assert date in context.get_content_string()

    for number, status in status_by_turn.items():
        current, following = model.requests[2 * number + 1 : 2 * number + 3]
        appended = "\n".join(m.get_content_string() for m in following.messages[len(current.messages) :])
        if status is None:
            assert 'key="personal_status"' not in appended
        else:
            assert f'"{status}"' in appended

    for number, origin in enumerate(origins.values()):
        if origin.silent:
            before, silent = model.requests[2 * number : 2 * number + 2]
            appended = "\n".join(m.get_content_string() for m in silent.messages[len(before.messages) :])
            assert appended.count('key="silent_schedule_delivery"') == 1


@pytest.mark.asyncio
async def test_screenshots_extend_the_previous_turns_prompt_cache_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dispatch real tool results, persist the turn, then check the next provider request replays those bytes."""
    shots = [Image(id=f"shot-{i}", content=f"screenshot {i}".encode(), mime_type="image/png") for i in range(2)]

    class SnapTools(Toolkit):
        name = "snapshots"

        @tool(read_only=True)
        def snap(self) -> ToolValue:
            """Capture two screenshots."""
            return ToolValue(content="Captured the screen.", images=shots)

    bot = await _streaming_bot(tmp_path)
    bot.config.agents[bot.agent_name].tools = [ToolConfigEntry(name="snapshots")]
    model = ScriptedModel([calls(tool_call("snap", "capture")), answer("Captured."), answer("Next turn.")])
    install_model_providers(monkeypatch, {"default": model})
    runner = unwrap_extracted_collaborator(bot._response_runner)
    with (
        registered_toolkit("snapshots", SnapTools, function_names=("snap",)),
        patch_response_runner_module(should_use_streaming=AsyncMock(return_value=False), typing_indicator=_noop_typing),
    ):
        for event_id in ("$event1", "$event2"):
            target = _target(thread_id="$root", reply_to_event_id=event_id)
            assert await runner.generate_response(_plain_request(target, source_event_id=event_id)) == Owned()

    _, captured, following = model.requests
    assert [image for message in captured.messages for image in message.images or ()] == shots
    assert _first_change(captured, following) is None


@pytest.mark.asyncio
async def test_volatile_hook_note_follows_each_team_member_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A member gets a system hook item once, even when a message hook returns an equal item."""
    bot = await _streaming_bot(tmp_path)
    note = "Read the incident log before answering."
    task = "Summarize the incident."

    @hook(EVENT_MESSAGE_ENRICH)
    async def message_note(ctx: MessageEnrichContext) -> None:
        ctx.add_metadata("incident", note, persist=False)

    @hook(EVENT_SYSTEM_ENRICH)
    async def system_note(ctx: SystemEnrichContext) -> EnrichmentItem:
        ctx.add_instruction("room_instructions", "An attempt to claim the reserved key.")
        return EnrichmentItem(key="incident", text=note, persist=False)

    hooks = bot.orchestrator.hook_registry_state
    hooks.registry = hooks.registry.with_callbacks((message_note, system_note))
    model = ScriptedModel(
        [
            calls(tool_call("delegate_task_to_member", "delegate", member_id=bot.agent_name, task=task)),
            answer("Member answer."),
            answer("Team answer."),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    runner = unwrap_extracted_collaborator(bot._response_runner)
    with patch_response_runner_module(
        should_use_streaming=AsyncMock(return_value=False),
        typing_indicator=_noop_typing,
    ):
        assert (
            await runner.generate_team_response_helper(
                _message_turn(),
                member_names=[bot.agent_name],
                team_mode="coordinate",
            )
            == Owned()
        )

    assert all(
        "An attempt to claim the reserved key." not in message.get_content_string()
        for request in model.requests
        for message in request.messages
    )
    leader, member, _ = model.requests
    assert sum(message.get_content_string().count(note) for message in leader.messages) == 2
    task_message, context = [message for message in member.messages if message.role == "user"]
    assert task_message.get_content_string() == task
    assert context.is_turn_context
    assert note in context.get_content_string()
    assert sum(message.get_content_string().count(note) for message in member.messages) == 1
