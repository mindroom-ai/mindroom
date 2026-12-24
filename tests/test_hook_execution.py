"""Tests for hook execution helpers and runtime integration."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import nio
import pytest
from structlog.testing import capture_logs

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.plugin import PluginEntryConfig
from mindroom.constants import HOOK_MESSAGE_RECEIVED_DEPTH_KEY, ORIGINAL_SENDER_KEY, ROUTER_AGENT_NAME
from mindroom.hooks.context import (
    AfterAnswerContext,
    AgentLifecycleContext,
    BeforeRequestContext,
    BeforeResponseContext,
    CustomEventContext,
    FinalResponseDraft,
    FinalResponseTransformContext,
    HookBindings,
    MessageEnrichContext,
    MessageEnvelope,
    MessageReceivedContext,
    ReactionReceivedContext,
    ResponseDraft,
    SystemEnrichContext,
)
from mindroom.hooks.decorators import hook
from mindroom.hooks.execution import (
    emit,
    emit_after_answer,
    emit_before_request,
    emit_collect,
    emit_final_response_transform,
    emit_transform,
)
from mindroom.hooks.matrix_admin import build_hook_matrix_admin
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.hooks.state import build_hook_room_state_putter, build_hook_room_state_querier
from mindroom.hooks.types import (
    EVENT_AGENT_STARTED,
    EVENT_BOT_READY,
    EVENT_MESSAGE_BEFORE_RESPONSE,
    EVENT_MESSAGE_ENRICH,
    EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM,
    EVENT_MESSAGE_RECEIVED,
    EVENT_REACTION_RECEIVED,
    EVENT_SYSTEM_ENRICH,
    EnrichmentItem,
)
from mindroom.logging_config import get_logger
from mindroom.message_target import MessageTarget
from mindroom.room_steward import room_steward
from mindroom.session_ids import create_session_id
from mindroom.steward_duties import runs_room_hooks
from mindroom.tool_system.runtime_context import custom_event_scope, emit_custom_event, tool_runtime_context
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.support.turn_inputs import message_origin

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.event_journal.store import EventJournalStore


def _config(tmp_path: Path) -> Config:
    runtime_paths = test_runtime_paths(tmp_path)
    return bind_runtime_paths(
        Config(
            agents={
                "code": AgentConfig(display_name="Code", rooms=["!room:localhost"]),
            },
        ),
        runtime_paths,
    )


def _plugin(name: str, callbacks: list[object], settings: dict[str, object] | None = None) -> object:
    return type(
        "PluginStub",
        (),
        {
            "name": name,
            "discovered_hooks": tuple(callbacks),
            "discovered_automations": (),
            "entry_config": PluginEntryConfig(path=f"./plugins/{name}", settings=settings or {}),
            "plugin_order": 0,
        },
    )()


def _envelope(
    *,
    agent_name: str = "code",
    body: str = "hello",
    room_id: str = "!room:localhost",
    message_received_depth: int = 0,
) -> MessageEnvelope:
    return MessageEnvelope(
        source_event_id="$event",
        target=MessageTarget.resolve(room_id, None, "$event"),
        body=body,
        attachment_ids=(),
        mentioned_agents=(),
        agent_name=agent_name,
        message_received_depth=message_received_depth,
        origin=message_origin(sender_id="@user:localhost", requester_id="@user:localhost", source_kind="message"),
    )


def _message_received_context(tmp_path: Path) -> MessageReceivedContext:
    config = _config(tmp_path)
    return MessageReceivedContext(
        event_name=EVENT_MESSAGE_RECEIVED,
        plugin_name="",
        settings={},
        config=config,
        runtime_paths=runtime_paths_for(config),
        logger=get_logger("tests.hooks").bind(event_name=EVENT_MESSAGE_RECEIVED),
        correlation_id="corr-received",
        envelope=_envelope(),
    )


def _message_enrich_context(tmp_path: Path) -> MessageEnrichContext:
    config = _config(tmp_path)
    return MessageEnrichContext(
        event_name=EVENT_MESSAGE_ENRICH,
        plugin_name="",
        settings={},
        config=config,
        runtime_paths=runtime_paths_for(config),
        logger=get_logger("tests.hooks").bind(event_name=EVENT_MESSAGE_ENRICH),
        correlation_id="corr-enrich",
        envelope=_envelope(body="hello"),
        target_entity_name="code",
        target_member_names=None,
    )


def _before_response_context(tmp_path: Path) -> BeforeResponseContext:
    config = _config(tmp_path)
    return BeforeResponseContext(
        event_name=EVENT_MESSAGE_BEFORE_RESPONSE,
        plugin_name="",
        settings={},
        config=config,
        runtime_paths=runtime_paths_for(config),
        logger=get_logger("tests.hooks").bind(event_name=EVENT_MESSAGE_BEFORE_RESPONSE),
        correlation_id="corr-before",
        draft=ResponseDraft(
            response_text="start",
            response_kind="ai",
            tool_trace=None,
            extra_content=None,
            envelope=_envelope(),
        ),
    )


def _custom_event_context(tmp_path: Path) -> CustomEventContext:
    config = _config(tmp_path)
    return CustomEventContext(
        event_name="todo:item_added",
        plugin_name="",
        settings={},
        config=config,
        runtime_paths=runtime_paths_for(config),
        logger=get_logger("tests.hooks").bind(event_name="todo:item_added"),
        correlation_id="corr-custom",
        payload={"depth": 0},
        source_plugin="todo",
        room_id="!room:localhost",
        thread_id=None,
        sender_id="@user:localhost",
    )


def _final_response_transform_context(
    tmp_path: Path,
    *,
    agent_name: str = "code",
    room_id: str = "!room:localhost",
    message_received_depth: int = 0,
    message_sender: object | None = None,
) -> FinalResponseTransformContext:
    config = _config(tmp_path)
    return FinalResponseTransformContext(
        event_name=EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM,
        plugin_name="",
        settings={},
        config=config,
        runtime_paths=runtime_paths_for(config),
        logger=get_logger("tests.hooks").bind(event_name=EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM),
        correlation_id="corr-final-transform",
        draft=FinalResponseDraft(
            response_text="start",
            response_kind="ai",
            envelope=_envelope(
                agent_name=agent_name,
                room_id=room_id,
                message_received_depth=message_received_depth,
            ),
        ),
        message_sender=message_sender,
    )


def test_unbound_hook_context_is_inactive(tmp_path: Path) -> None:
    """A context without lifecycle bindings must fail closed."""
    assert _message_received_context(tmp_path).is_active() is False


def test_final_response_transform_builtin_event_can_register() -> None:
    """The final-response transform event should be accepted as a built-in hook."""

    @hook(EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM)
    async def final_transform(ctx: object) -> None:
        del ctx

    registry = HookRegistry.from_plugins([_plugin("transform-plugin", [final_transform])])

    assert registry.has_hooks(EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM)


def test_final_response_transform_draft_is_text_only() -> None:
    """Final-response transform drafts should not expose suppression or metadata fields."""
    field_names = set(FinalResponseDraft.__dataclass_fields__)

    assert field_names == {"response_text", "response_kind", "envelope"}


@pytest.mark.asyncio
async def test_emit_observer_continues_after_failure_and_propagates_suppression(tmp_path: Path) -> None:
    """Observer failures should not stop later hooks or lose suppression changes."""
    seen: list[str] = []

    @hook(EVENT_MESSAGE_RECEIVED, priority=10)
    async def failing_hook(ctx: MessageReceivedContext) -> None:
        del ctx
        seen.append("failing")
        raise RuntimeError

    @hook(EVENT_MESSAGE_RECEIVED, priority=20)
    async def suppressing_hook(ctx: MessageReceivedContext) -> None:
        seen.append("suppressing")
        ctx.suppress = True

    registry = HookRegistry.from_plugins([_plugin("observer-plugin", [failing_hook, suppressing_hook])])
    context = _message_received_context(tmp_path)

    await emit(registry, EVENT_MESSAGE_RECEIVED, context)

    assert seen == ["failing", "suppressing"]
    assert context.suppress is True


@pytest.mark.asyncio
async def test_bound_hook_context_tracks_whether_its_registry_is_still_active(
    tmp_path: Path,
) -> None:
    """Long-running hooks can stop work after their registry is replaced."""
    observed: list[bool] = []

    @hook(EVENT_MESSAGE_RECEIVED)
    async def observer(ctx: MessageReceivedContext) -> None:
        observed.append(ctx.is_active())
        registry_state.registry = replacement_registry
        observed.append(ctx.is_active())

    active_registry = HookRegistry.from_plugins([_plugin("observer-plugin", [observer])])
    replacement_registry = HookRegistry.empty()
    registry_state = HookRegistryState(active_registry)
    context = replace(
        _message_received_context(tmp_path),
        _hook_registry_state=registry_state,
    )

    await emit(active_registry, EVENT_MESSAGE_RECEIVED, context)

    assert observed == [True, False]


@pytest.mark.asyncio
async def test_emit_observer_isolates_system_exit_from_plugin_hook(tmp_path: Path) -> None:
    """Plugin hooks should not be able to terminate the host process."""
    seen: list[str] = []

    @hook(EVENT_MESSAGE_RECEIVED, priority=10)
    async def exiting_hook(ctx: MessageReceivedContext) -> None:
        del ctx
        seen.append("exiting")
        message = "plugin exit"
        raise SystemExit(message)

    @hook(EVENT_MESSAGE_RECEIVED, priority=20)
    async def suppressing_hook(ctx: MessageReceivedContext) -> None:
        seen.append("suppressing")
        ctx.suppress = True

    registry = HookRegistry.from_plugins([_plugin("observer-plugin", [exiting_hook, suppressing_hook])])
    context = _message_received_context(tmp_path)

    await emit(registry, EVENT_MESSAGE_RECEIVED, context)

    assert seen == ["exiting", "suppressing"]
    assert context.suppress is True


@pytest.mark.asyncio
async def test_emit_observer_propagates_keyboard_interrupt_from_plugin_hook(tmp_path: Path) -> None:
    """Operator interrupts from hooks should still terminate execution."""

    @hook(EVENT_MESSAGE_RECEIVED, priority=10)
    async def interrupting_hook(ctx: MessageReceivedContext) -> None:
        del ctx
        message = "stop"
        raise KeyboardInterrupt(message)

    registry = HookRegistry.from_plugins([_plugin("observer-plugin", [interrupting_hook])])
    context = _message_received_context(tmp_path)

    with pytest.raises(KeyboardInterrupt):
        await emit(registry, EVENT_MESSAGE_RECEIVED, context)


@pytest.mark.asyncio
async def test_emit_collect_merges_in_hook_order_and_isolates_per_hook_state(tmp_path: Path) -> None:
    """Collectors should run concurrently but merge results in registry order."""

    @hook(EVENT_MESSAGE_ENRICH, priority=10)
    async def slow_first(ctx: MessageEnrichContext) -> None:
        await asyncio.sleep(0.02)
        ctx.add_metadata("first", "slow")

    @hook(EVENT_MESSAGE_ENRICH, priority=20)
    async def fast_second(ctx: MessageEnrichContext) -> None:
        ctx.add_metadata("second", "fast")

    registry = HookRegistry.from_plugins([_plugin("collector-plugin", [slow_first, fast_second])])
    context = _message_enrich_context(tmp_path)

    items = await emit_collect(registry, EVENT_MESSAGE_ENRICH, context)

    assert [item.key for item in items] == ["first", "second"]
    assert context._items == []


@pytest.mark.asyncio
@pytest.mark.parametrize("event_name", [EVENT_MESSAGE_ENRICH, EVENT_SYSTEM_ENRICH])
@pytest.mark.parametrize("failure", ["exception", "timeout"])
async def test_emit_collect_discards_failed_hook_items(
    tmp_path: Path,
    event_name: str,
    failure: str,
) -> None:
    """A failed collector contributes nothing while successful collectors survive."""

    @hook(event_name, priority=10, timeout_ms=10)
    async def failing(ctx: MessageEnrichContext | SystemEnrichContext) -> None:
        if isinstance(ctx, MessageEnrichContext):
            ctx.add_metadata("partial", "must be discarded")
            ctx.add_metadata("transient", "must also be discarded", persist=False)
        else:
            ctx.add_instruction("partial", "must be discarded")
        if failure == "timeout":
            await asyncio.Event().wait()
        message = "collector failed after appending items"
        raise RuntimeError(message)

    @hook(event_name, priority=20)
    async def healthy(ctx: MessageEnrichContext | SystemEnrichContext) -> EnrichmentItem:
        if isinstance(ctx, MessageEnrichContext):
            ctx.add_metadata("healthy", "keep appended item")
        else:
            ctx.add_instruction("healthy", "keep appended item")
        return EnrichmentItem(key="returned", text="keep returned item")

    registry = HookRegistry.from_plugins([_plugin("collectors", [failing, healthy])])
    config = _config(tmp_path)
    context_type = MessageEnrichContext if event_name == EVENT_MESSAGE_ENRICH else SystemEnrichContext
    context = context_type(
        event_name=event_name,
        plugin_name="",
        settings={},
        config=config,
        runtime_paths=runtime_paths_for(config),
        logger=get_logger("tests.hooks").bind(event_name=event_name),
        correlation_id="corr-failed-collector",
        envelope=_envelope(),
        target_entity_name="code",
        target_member_names=None,
    )

    items = await emit_collect(registry, event_name, context)

    assert [item.key for item in items] == ["healthy", "returned"]
    assert context._items == []


@pytest.mark.asyncio
async def test_emit_transform_keeps_previous_draft_when_one_hook_fails(tmp_path: Path) -> None:
    """Transformer failures should not discard changes from earlier hooks."""

    @hook(EVENT_MESSAGE_BEFORE_RESPONSE, priority=10)
    async def append_one(ctx: BeforeResponseContext) -> None:
        ctx.draft.response_text += " one"

    @hook(EVENT_MESSAGE_BEFORE_RESPONSE, priority=20)
    async def fail_midway(ctx: BeforeResponseContext) -> None:
        del ctx
        raise RuntimeError

    @hook(EVENT_MESSAGE_BEFORE_RESPONSE, priority=30)
    async def append_three(ctx: BeforeResponseContext) -> ResponseDraft:
        return replace(ctx.draft, response_text=f"{ctx.draft.response_text} three")

    registry = HookRegistry.from_plugins([_plugin("transform-plugin", [append_one, fail_midway, append_three])])

    result = await emit_transform(registry, EVENT_MESSAGE_BEFORE_RESPONSE, _before_response_context(tmp_path))

    assert result.response_text == "start one three"


@pytest.mark.asyncio
async def test_emit_transform_propagates_cancelled_error_for_before_response(tmp_path: Path) -> None:
    """message:before_response should still propagate cancellation on the pre-send path."""

    @hook(EVENT_MESSAGE_BEFORE_RESPONSE)
    async def cancelled(ctx: BeforeResponseContext) -> None:
        ctx.draft.response_text = "cancelled"
        cancel_reason = "stop"
        raise asyncio.CancelledError(cancel_reason)

    registry = HookRegistry.from_plugins([_plugin("before-plugin", [cancelled])])

    with pytest.raises(asyncio.CancelledError, match="stop"):
        await emit_transform(registry, EVENT_MESSAGE_BEFORE_RESPONSE, _before_response_context(tmp_path))


@pytest.mark.asyncio
async def test_emit_final_response_transform_returns_replacement_and_runs_serially(tmp_path: Path) -> None:
    """Final-response hooks should apply returned replacements in serial order."""
    seen: list[tuple[str, str]] = []

    @hook(EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM, priority=10)
    async def replace_text(ctx: FinalResponseTransformContext) -> FinalResponseDraft:
        seen.append(("replace", ctx.draft.response_text))
        return FinalResponseDraft(
            response_text="first",
            response_kind=ctx.draft.response_kind,
            envelope=ctx.draft.envelope,
        )

    @hook(EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM, priority=20)
    async def append_latest(ctx: FinalResponseTransformContext) -> None:
        seen.append(("append", ctx.draft.response_text))
        ctx.draft.response_text = f"{ctx.draft.response_text} second"

    registry = HookRegistry.from_plugins([_plugin("transform-plugin", [replace_text, append_latest])])

    result = await emit_final_response_transform(
        registry,
        EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM,
        _final_response_transform_context(tmp_path),
    )

    assert seen == [("replace", "start"), ("append", "first")]
    assert result.response_text == "first second"


@pytest.mark.asyncio
async def test_emit_final_response_transform_preserves_previous_draft_on_failures(tmp_path: Path) -> None:
    """Timeouts, cancellations, and exceptions should leave the prior final draft unchanged."""
    seen: list[str] = []

    @hook(EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM, priority=10, timeout_ms=5)
    async def timeout_hook(ctx: FinalResponseTransformContext) -> None:
        seen.append("timeout")
        ctx.draft.response_text = "timeout"
        await asyncio.sleep(0.02)

    @hook(EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM, priority=20)
    async def cancelled_hook(ctx: FinalResponseTransformContext) -> None:
        seen.append("cancelled")
        ctx.draft.response_text = "cancelled"
        cancel_reason = "stop"
        raise asyncio.CancelledError(cancel_reason)

    @hook(EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM, priority=30)
    async def failing_hook(ctx: FinalResponseTransformContext) -> None:
        seen.append("error")
        ctx.draft.response_text = "error"
        error_message = "boom"
        raise RuntimeError(error_message)

    @hook(EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM, priority=40)
    async def succeeding_hook(ctx: FinalResponseTransformContext) -> None:
        seen.append(ctx.draft.response_text)
        ctx.draft.response_text = f"{ctx.draft.response_text} ok"

    registry = HookRegistry.from_plugins(
        [_plugin("transform-plugin", [timeout_hook, cancelled_hook, failing_hook, succeeding_hook])],
    )

    result = await emit_final_response_transform(
        registry,
        EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM,
        _final_response_transform_context(tmp_path),
    )

    assert seen == ["timeout", "cancelled", "error", "start"]
    assert result.response_text == "start ok"


@pytest.mark.asyncio
async def test_emit_final_response_transform_respects_agent_and_room_scope(tmp_path: Path) -> None:
    """Final-response transform hooks should still honor agent and room filters."""
    seen: list[str] = []

    @hook(EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM, agents=["other"])
    async def wrong_agent(ctx: FinalResponseTransformContext) -> None:
        seen.append(f"agent:{ctx.draft.response_text}")

    @hook(EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM, rooms=["!other:localhost"])
    async def wrong_room(ctx: FinalResponseTransformContext) -> None:
        seen.append(f"room:{ctx.draft.response_text}")

    @hook(EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM, agents=["code"], rooms=["!room:localhost"])
    async def in_scope(ctx: FinalResponseTransformContext) -> None:
        seen.append(ctx.draft.response_text)
        ctx.draft.response_text = f"{ctx.draft.response_text} scoped"

    registry = HookRegistry.from_plugins([_plugin("transform-plugin", [wrong_agent, wrong_room, in_scope])])

    result = await emit_final_response_transform(
        registry,
        EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM,
        _final_response_transform_context(tmp_path),
    )

    assert seen == ["start"]
    assert result.response_text == "start scoped"


@pytest.mark.asyncio
async def test_emit_runs_reaction_hooks_only_in_their_rooms(tmp_path: Path) -> None:
    """Reaction hooks should honor their room filters."""
    seen: list[str] = []

    @hook(EVENT_REACTION_RECEIVED, rooms=["!other:localhost"])
    async def wrong_room(ctx: ReactionReceivedContext) -> None:
        seen.append(f"room:{ctx.reaction_key}")

    @hook(EVENT_REACTION_RECEIVED, rooms=["!room:localhost"])
    async def in_room(ctx: ReactionReceivedContext) -> None:
        seen.append(ctx.reaction_key)

    config = _config(tmp_path)
    context = ReactionReceivedContext(
        event_name=EVENT_REACTION_RECEIVED,
        config=config,
        runtime_paths=runtime_paths_for(config),
        correlation_id="corr-reaction",
        room_id="!room:localhost",
        event_id="$reaction",
        sender_id="@user:localhost",
        reaction_key="+1",
        target_event_id="$event",
        thread_id=None,
    )

    await emit(
        HookRegistry.from_plugins([_plugin("reaction-plugin", [wrong_room, in_room])]),
        EVENT_REACTION_RECEIVED,
        context,
    )

    assert seen == ["+1"]


@pytest.mark.asyncio
async def test_emit_final_response_transform_preserves_send_requester_and_depth(tmp_path: Path) -> None:
    """Final-response transform hooks should preserve requester and synthetic depth on sends."""
    sent: list[tuple[str, str, str | None, str, dict[str, object] | None, bool]] = []

    async def sender(
        room_id: str,
        body: str,
        thread_id: str | None,
        source_hook: str,
        extra_content: dict[str, object] | None,
        *,
        trigger_dispatch: bool = False,
        mentions: list[str] | None = None,
        wake_mentioned: bool = True,
    ) -> str | None:
        del mentions, wake_mentioned
        sent.append((room_id, body, thread_id, source_hook, extra_content, trigger_dispatch))
        return "$hook-event"

    @hook(EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM)
    async def send_follow_up(ctx: FinalResponseTransformContext) -> None:
        await ctx.send_message("!room:localhost", "follow-up", trigger_dispatch=True)

    registry = HookRegistry.from_plugins([_plugin("transform-plugin", [send_follow_up])])

    result = await emit_final_response_transform(
        registry,
        EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM,
        _final_response_transform_context(
            tmp_path,
            message_received_depth=1,
            message_sender=sender,
        ),
    )

    assert result.response_text == "start"
    assert sent == [
        (
            "!room:localhost",
            "follow-up",
            None,
            "transform-plugin:message:final_response_transform",
            {
                ORIGINAL_SENDER_KEY: "@user:localhost",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 2,
            },
            True,
        ),
    ]


@pytest.mark.asyncio
async def test_emit_recursion_guard_drops_nested_custom_events_after_depth_three(tmp_path: Path) -> None:
    """Nested custom events should stop once the recursion depth guard is hit."""
    seen_depths: list[int] = []

    @hook("todo:item_added")
    async def recursive_hook(ctx: CustomEventContext) -> None:
        depth = int(ctx.payload["depth"])
        seen_depths.append(depth)
        if depth < 5:
            await emit(
                registry,
                "todo:item_added",
                replace(ctx, payload={"depth": depth + 1}),
            )

    registry = HookRegistry.from_plugins([_plugin("todo-plugin", [recursive_hook])])

    await emit(registry, "todo:item_added", _custom_event_context(tmp_path))

    assert seen_depths == [0, 1, 2]


@pytest.mark.asyncio
async def test_emit_gives_each_hook_its_plugin_name_settings_and_logger(tmp_path: Path) -> None:
    """Each hook gets its plugin's name, its own copy of its settings, and a logger naming its plugin and hook.

    A hook's write to a setting, nested or not, reaches neither the plugin's config entry nor a later call.
    """
    seen: list[tuple[str, dict[str, object]]] = []

    @hook("todo:item_added", priority=10)
    async def audit(ctx: CustomEventContext) -> None:
        seen.append((ctx.plugin_name, deepcopy(ctx.settings)))
        ctx.settings["mode"] = "changed"
        ctx.settings["nested"]["rooms"].append("!changed")
        ctx.logger.info("audited")

    @hook("todo:item_added", priority=20)
    async def notify(ctx: CustomEventContext) -> None:
        seen.append((ctx.plugin_name, deepcopy(ctx.settings)))

    audit_plugin = _plugin("audit-plugin", [audit], settings={"mode": "fast", "nested": {"rooms": ["!a"]}})
    registry = HookRegistry.from_plugins(
        [audit_plugin, _plugin("notify-plugin", [notify], settings={"mode": "slow"})],
    )
    context = _custom_event_context(tmp_path)

    with capture_logs() as logs:
        await emit(registry, "todo:item_added", context)
        await emit(registry, "todo:item_added", context)

    audit_settings = {"mode": "fast", "nested": {"rooms": ["!a"]}}
    assert seen == [("audit-plugin", audit_settings), ("notify-plugin", {"mode": "slow"})] * 2
    assert audit_plugin.entry_config.settings == audit_settings
    audited = [entry for entry in logs if entry["event"] == "audited"]
    assert [(entry["plugin_name"], entry["hook_name"], entry["event_name"]) for entry in audited] == [
        ("audit-plugin", "audit", "todo:item_added"),
    ] * 2


@pytest.mark.asyncio
async def test_emit_custom_event_uses_runtime_context_and_plugin_state_root(tmp_path: Path) -> None:
    """Tool-side custom events should flow through the hook registry and shared storage root."""
    seen: list[tuple[str, str, Path, dict[str, object] | None, bool, str | None]] = []

    @hook("todo:item_added")
    async def audit_hook(ctx: CustomEventContext) -> None:
        query_result = await ctx.query_room_state("!room:localhost", "m.room.name", "")
        put_result = await ctx.put_room_state(
            "!room:localhost",
            "com.mindroom.thread.tags",
            "$thread",
            {"tags": {"wip": True}},
        )
        assert ctx.matrix_admin is not None
        alias_room_id = await ctx.matrix_admin.resolve_alias("#todo-room:localhost")
        seen.append(
            (ctx.payload["item_id"], ctx.source_plugin, ctx.state_root, query_result, put_result, alias_room_id),
        )

    config = _config(tmp_path)
    runtime_paths = runtime_paths_for(config)
    registry = HookRegistry.from_plugins([_plugin("todo-plugin", [audit_hook])])
    client = AsyncMock()
    client.homeserver = "http://localhost:8008"
    client.room_get_state_event.return_value = SimpleNamespace(content={"name": "Lobby"})
    client.room_put_state.return_value = object()
    client.room_resolve_alias.return_value = nio.RoomResolveAliasResponse(
        room_alias="#todo-room:localhost",
        room_id="!todo-room:localhost",
        servers=["localhost"],
    )
    tool_context = make_test_tool_runtime_context(
        agent_name="code",
        target=MessageTarget(
            room_id="!room:localhost",
            source_thread_id=None,
            resolved_thread_id="$event",
            reply_to_event_id=None,
            session_id=create_session_id("!room:localhost", "$event"),
        ),
        requester_id="@user:localhost",
        client=client,
        config=config,
        runtime_paths=runtime_paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        hooks=HookBindings(
            registry=registry,
            matrix_admin=build_hook_matrix_admin(client, runtime_paths),
            room_state_querier=build_hook_room_state_querier(client),
            room_state_putter=build_hook_room_state_putter(client),
        ),
        correlation_id="corr-tool",
    )

    with tool_runtime_context(tool_context), custom_event_scope():
        await emit_custom_event("todo", "todo:item_added", {"item_id": "123"})

    expected_root = runtime_paths.storage_root / "plugins" / "todo-plugin"
    assert seen == [("123", "todo", expected_root, {"name": "Lobby"}, True, "!todo-room:localhost")]
    assert expected_root.is_dir()
    client.room_get_state_event.assert_awaited_once_with("!room:localhost", "m.room.name", "")
    client.room_put_state.assert_awaited_once_with(
        "!room:localhost",
        "com.mindroom.thread.tags",
        {"tags": {"wip": True}},
        state_key="$thread",
    )
    client.room_resolve_alias.assert_awaited_once_with("#todo-room:localhost")


_STEWARD_ROOM = "!room:localhost"


def _stewarded_registry(
    callbacks: list[object],
    powers: dict[str, int],
    journal_store: EventJournalStore,
) -> HookRegistryState:
    """Compile hooks for a runtime whose running bots in the room hold ``powers``, by entity name."""
    levels = SimpleNamespace(get_user_level=lambda user_id: powers[user_id.split(":")[0].removeprefix("@")])
    bots = {
        name: SimpleNamespace(
            agent_name=name,
            running=True,
            client=SimpleNamespace(
                user_id=f"@{name}:localhost",
                rooms={_STEWARD_ROOM: SimpleNamespace(power_levels=levels)},
            ),
        )
        for name in powers
    }
    orchestrator = SimpleNamespace(
        room_steward=lambda room_id: room_steward(bots, room_id),
        event_journal_store=lambda: journal_store,
    )
    registry = HookRegistry.from_plugins([_plugin("scoped", callbacks)])
    return HookRegistryState(registry, room_hook_owner=partial(runs_room_hooks, orchestrator))


async def _emit_message_as(
    runtime: HookRegistryState,
    tmp_path: Path,
    agent_name: str,
    skip_plugin_names: frozenset[str] = frozenset(),
    event_id: str = "$event",
) -> None:
    """Emit the one room message as the bot of that name does when its own copy arrives."""
    context = replace(
        _message_received_context(tmp_path),
        envelope=replace(_envelope(agent_name=agent_name), source_event_id=event_id),
        skip_plugin_names=skip_plugin_names,
        _hook_registry_state=runtime.lifetime(agent_name),
    )
    await emit(runtime.registry, EVENT_MESSAGE_RECEIVED, context)


def _recording_hook(scope: str, calls: list[str]) -> object:
    @hook(EVENT_MESSAGE_RECEIVED, scope=scope)
    async def record(ctx: MessageReceivedContext) -> None:
        calls.append(ctx.envelope.agent_name)

    return record


@pytest.mark.asyncio
@pytest.mark.parametrize("arrival", [("code", "router", "research"), ("research", "router", "code")])
async def test_room_scope_runs_once_with_three_bots_in_room(
    tmp_path: Path,
    journal_store: EventJournalStore,
    arrival: tuple[str, ...],
) -> None:
    """Three bots emit one message in either order, and its room-scoped hook runs on the first emission only."""
    calls: list[str] = []
    registry = _stewarded_registry(
        [_recording_hook("room", calls)],
        {"router": 100, "code": 0, "research": 0},
        journal_store,
    )

    for agent_name in arrival:
        await _emit_message_as(registry, tmp_path, agent_name)

    assert calls == [arrival[0]]
    assert await journal_store.room_event_owner(_STEWARD_ROOM, "$event", "hook:message:received") == arrival[0]


@pytest.mark.asyncio
async def test_room_scope_runs_on_another_bot_when_the_steward_denies_the_sender(
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """A steward whose own access denies the sender never emits the event, and the bots that admit them run it once."""
    calls: list[str] = []

    @hook(EVENT_REACTION_RECEIVED, scope="room")
    async def on_reaction(ctx: ReactionReceivedContext) -> None:
        calls.append(f"reaction:{ctx.event_id}")

    registry = _stewarded_registry(
        [_recording_hook("room", calls), on_reaction],
        {"router": 100, "code": 0, "research": 0},
        journal_store,
    )

    for agent_name in ("code", "research"):
        await _emit_message_as(registry, tmp_path, agent_name)
        reaction = ReactionReceivedContext(
            event_name=EVENT_REACTION_RECEIVED,
            config=_config(tmp_path),
            runtime_paths=runtime_paths_for(_config(tmp_path)),
            correlation_id="corr-reaction",
            room_id=_STEWARD_ROOM,
            event_id="$reaction",
            sender_id="@user:localhost",
            reaction_key="👍",
            target_event_id="$event",
            thread_id=None,
            _hook_registry_state=registry.lifetime(agent_name),
        )
        await emit(registry.registry, EVENT_REACTION_RECEIVED, reaction)

    assert calls == ["code", "reaction:$reaction"]


@pytest.mark.asyncio
async def test_room_scope_claims_only_for_an_emission_with_a_matching_hook(
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """An emission whose room-scoped hooks are all filtered out takes no claim, so a later bot's emission runs them."""
    calls: list[str] = []
    registry = _stewarded_registry([_recording_hook("room", calls)], {"research": 0, "code": 0}, journal_store)

    await _emit_message_as(registry, tmp_path, "research", skip_plugin_names=frozenset({"scoped"}))
    assert await journal_store.room_event_owner(_STEWARD_ROOM, "$event", "hook:message:received") is None
    await _emit_message_as(registry, tmp_path, "code")

    assert calls == ["code"]


@pytest.mark.asyncio
async def test_router_alias_runs_once_per_message_in_a_room_without_owner(
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """A hook still filtered to the router runs once per message where no owner account is, on the first agent."""
    calls: list[str] = []

    @hook(EVENT_MESSAGE_RECEIVED, agents=(ROUTER_AGENT_NAME,))
    async def aliased(ctx: MessageReceivedContext) -> None:
        calls.append(ctx.envelope.agent_name)

    registry = _stewarded_registry([aliased], {"research": 0, "code": 0}, journal_store)

    for agent_name in ("research", "code"):
        await _emit_message_as(registry, tmp_path, agent_name)

    assert calls == ["research"]


@pytest.mark.asyncio
async def test_room_scope_runs_once_when_steward_changes_between_emissions(
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """The first emission keeps the claim, so a bot that becomes steward later does not run the hook again or instead."""
    calls: list[str] = []
    powers = {"research": 0, "code": 0}
    registry = _stewarded_registry([_recording_hook("room", calls)], powers, journal_store)

    await _emit_message_as(registry, tmp_path, "research")
    powers["code"] = 100
    await _emit_message_as(registry, tmp_path, "code")

    assert calls == ["research"]


@pytest.mark.asyncio
async def test_room_scope_on_an_event_without_a_matrix_event_runs_for_the_steward_only(
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """An event one bot emits for itself runs its room-scoped hooks only when that bot is the room's steward."""

    @hook(EVENT_MESSAGE_ENRICH, scope="room")
    async def enrich(ctx: MessageEnrichContext) -> None:
        ctx.add_metadata("steward", "ran")

    registry = _stewarded_registry([enrich], {"research": 0, "code": 0}, journal_store)

    async def items_as(agent_name: str) -> list[str]:
        context = replace(_message_enrich_context(tmp_path), _hook_registry_state=registry.lifetime(agent_name))
        return [item.key for item in await emit_collect(registry.registry, EVENT_MESSAGE_ENRICH, context)]

    assert (await items_as("research"), await items_as("code")) == ([], ["steward"])
    assert await journal_store.room_event_owner(_STEWARD_ROOM, "$event", "hook:message:enrich") is None


@pytest.mark.asyncio
async def test_agent_scope_still_runs_per_bot(tmp_path: Path, journal_store: EventJournalStore) -> None:
    """A hook that names no scope runs on every bot's emission, as before."""
    calls: list[str] = []
    registry = _stewarded_registry(
        [_recording_hook("agent", calls)],
        {"router": 100, "code": 0, "research": 0},
        journal_store,
    )

    for agent_name in ("code", "router", "research"):
        await _emit_message_as(registry, tmp_path, agent_name)

    assert calls == ["code", "router", "research"]


@pytest.mark.asyncio
async def test_service_scope_skipped_on_per_bot_ready(tmp_path: Path) -> None:
    """A bot's own bot:ready skips service-scoped hooks, and the runtime's own runs them and nothing else."""
    calls: list[str] = []

    @hook(EVENT_BOT_READY, scope="service")
    async def once_per_process(ctx: AgentLifecycleContext) -> None:
        calls.append(f"service:{ctx.entity_name}")

    @hook(EVENT_BOT_READY)
    async def per_bot(ctx: AgentLifecycleContext) -> None:
        calls.append(f"agent:{ctx.entity_name}")

    registry = HookRegistry.from_plugins([_plugin("scoped", [once_per_process, per_bot])])
    config = _config(tmp_path)

    def ready(entity_name: str) -> AgentLifecycleContext:
        return AgentLifecycleContext(
            event_name=EVENT_BOT_READY,
            config=config,
            runtime_paths=runtime_paths_for(config),
            correlation_id="corr-ready",
            entity_name=entity_name,
            entity_type="agent",
            rooms=(),
            matrix_user_id=f"@{entity_name}:localhost",
        )

    await emit(registry, EVENT_BOT_READY, ready("code"))
    await emit(registry, EVENT_BOT_READY, ready("router"), service=True)

    assert calls == ["agent:code", "service:router"]


@pytest.mark.asyncio
async def test_required_startup_hook_still_propagates_failure(tmp_path: Path) -> None:
    """A required startup observer aborts startup instead of returning a gate decision."""
    config = _config(tmp_path)

    @hook(EVENT_AGENT_STARTED, required=True)
    async def broken(_ctx: AgentLifecycleContext) -> None:
        raise ValueError

    registry = HookRegistry.from_plugins([_plugin("startup", [broken])])
    context = AgentLifecycleContext(
        event_name=EVENT_AGENT_STARTED,
        config=config,
        runtime_paths=runtime_paths_for(config),
        correlation_id="startup",
        entity_name="code",
        entity_type="agent",
        rooms=("!room:localhost",),
        matrix_user_id="@code:localhost",
    )
    with pytest.raises(RuntimeError, match="Required startup hook startup:broken failed"):
        await emit(registry, EVENT_AGENT_STARTED, context)


@pytest.mark.asyncio
async def test_nested_loop_hook_skips_log_the_events(tmp_path: Path) -> None:
    """A depth-limited rewrite or answer decision leaves an observable warning."""
    event = _custom_event_context(tmp_path)
    results: list[object] = []

    async def count_tokens(_messages: object) -> int:
        return 0

    common: dict[str, Any] = {
        "config": event.config,
        "runtime_paths": event.runtime_paths,
        "correlation_id": "loop",
        "agent_name": "code",
        "room_id": None,
        "requester_id": None,
        "thread_id": None,
        "session_id": None,
        "messages": (),
    }

    @hook("todo:item_added")
    async def nested(ctx: CustomEventContext) -> None:
        if (depth := int(ctx.payload["depth"])) < 2:
            await emit(registry, ctx.event_name, replace(ctx, payload={"depth": depth + 1}))
        else:
            results.append(
                await emit_before_request(
                    registry,
                    BeforeRequestContext(**common, model_name="default", token_limit=None, _count_tokens=count_tokens),
                ),
            )
            results.append(
                await emit_after_answer(registry, AfterAnswerContext(**common, answer="Done", continuations=0)),
            )

    registry = HookRegistry.from_plugins([_plugin("nested", [nested])])
    with capture_logs() as logs:
        await emit(registry, event.event_name, event)
    assert results == [None, None]
    assert [log["event_name"] for log in logs if log["log_level"] == "warning"] == [
        "turn:before_request",
        "turn:after_answer",
    ]
