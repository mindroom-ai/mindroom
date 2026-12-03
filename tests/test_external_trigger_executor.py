"""Tests for external trigger Matrix dispatch execution."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, create_autospec

import nio
import pytest
from structlog.testing import capture_logs

from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import ORIGINAL_SENDER_KEY, PER_FIRE_THREAD_ROOT_KEY, SOURCE_KIND_KEY
from mindroom.dispatch_source import (
    EXTERNAL_TRIGGER_SOURCE_KIND,
    is_automation_source_kind,
    source_kind_allows_trusted_original_sender,
    source_kind_bypasses_coalescing,
    source_kind_from_content,
)
from mindroom.entity_resolution import MissingManagedEntityAccountError, current_entity_id, entity_identity_registry
from mindroom.external_triggers.executor import (
    _build_external_trigger_text,
    execute_external_trigger,
    post_external_trigger_notice,
)
from mindroom.external_triggers.models import ExternalTriggerPayload
from mindroom.external_triggers.store import ExternalTriggerTarget, TriggerDeliverySnapshot
from mindroom.hooks.state import build_hook_room_state_putter
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
from mindroom.matrix.identity import managed_account_key
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.matrix.state import MatrixState
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE, TagRemovalTracker, ThreadTagsPermissionError
from mindroom.turn_restrictions import UNRESTRICTED
from tests.conftest import bind_runtime_paths, runtime_paths_for, test_runtime_paths
from tests.matrix_state_helpers import save_matrix_state

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from typing import Literal

    from mindroom.matrix.provenance import OutboundProvenance
    from mindroom.thread_tags import TagRemovalCallback
    from mindroom.turn_restrictions import TurnRestrictions


def _config(tmp_path: Path) -> Config:
    return bind_runtime_paths(
        Config(
            agents={
                "research": AgentConfig(display_name="Research"),
                "ops": AgentConfig(display_name="Ops"),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        test_runtime_paths(tmp_path),
    )


def _config_with_unprepared_stale_agent(tmp_path: Path) -> Config:
    config = bind_runtime_paths(
        Config(
            agents={
                "research": AgentConfig(display_name="Research"),
                "ops": AgentConfig(display_name="Ops"),
                "mindtest": AgentConfig(display_name="MindTest"),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    state = MatrixState.load(runtime_paths)
    state.accounts.pop(managed_account_key("mindtest"))
    save_matrix_state(state, runtime_paths)
    return config


def _snapshot(
    *,
    room_id: str = "!fixed:localhost",
    resolved_room_id: str | None = None,
    new_thread: bool = False,
    thread_id: str | None = "$thread-root",
    reopen_on_fire: bool = False,
) -> TriggerDeliverySnapshot:
    return TriggerDeliverySnapshot(
        trigger_id="campground",
        uid="uid",
        version=1,
        auth_epoch=1,
        config_generation=7,
        enabled=True,
        description="Campground",
        owner_user_id="@owner:localhost",
        created_by_agent_name="research",
        created_in_room_id="!fixed:localhost",
        target=ExternalTriggerTarget(
            room_id=room_id,
            thread_id=thread_id,
            agent="research",
            new_thread=new_thread,
            reopen_on_fire=reopen_on_fire,
        ),
        resolved_room_id=resolved_room_id or room_id,
        auth="ed25519",
        key_id="default",
        public_key="AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
        public_key_fingerprint="sha256:test",
        capability_token_hash=None,
        delivery_mode="reusable",
        allowed_kinds=("campground.availability",),
        replay_window_seconds=300,
        max_body_bytes=65536,
        replay_scope="uid:1",
    )


def _payload() -> ExternalTriggerPayload:
    return ExternalTriggerPayload(
        kind="campground.availability",
        title="Campground opened",
        message="Site 42 is available.",
        event_id="availability-42",
        data={"site": "42", "nested": {"z": 1, "a": 2}},
    )


def _payload_with_payload_controlled_mentions() -> ExternalTriggerPayload:
    return ExternalTriggerPayload(
        kind="campground.availability",
        title="@ops campground opened",
        message="Site 42 is available. Notify @ops.",
        event_id="availability-42",
        data={"assignee": "@ops", "nested": {"watcher": "@ops"}},
    )


def _conversation_reader(*, latest_thread_event_id: str | None = "$latest") -> AsyncMock:
    reader = AsyncMock()
    reader.latest_thread_event_id.return_value = latest_thread_event_id
    return reader


def test_build_external_trigger_message_text_mentions_agent_and_includes_payload_details() -> None:
    """External trigger text is built from configured target plus signed payload fields only."""
    text = _build_external_trigger_text("@research", _payload())

    assert text == (
        "@research Campground opened\n\n"
        "Site 42 is available.\n\n"
        "```json\n"
        "{\n"
        '  "nested": {\n'
        '    "a": 2,\n'
        '    "z": 1\n'
        "  },\n"
        '  "site": "42"\n'
        "}\n"
        "```"
    )
    assert "!fixed:localhost" not in text


def test_build_external_trigger_message_text_preserves_payload_mentions() -> None:
    """Signed payload text should stay visible exactly as supplied."""
    text = _build_external_trigger_text("@research", _payload_with_payload_controlled_mentions())

    assert "@ops campground opened" in text
    assert "Notify @ops." in text
    assert '"assignee": "@ops"' in text
    assert "(at)ops" not in text


def test_dispatch_source_recognizes_external_trigger_as_automation_and_trusted_source() -> None:
    """External trigger messages use automation semantics and trusted original-source metadata."""
    content = {SOURCE_KIND_KEY: EXTERNAL_TRIGGER_SOURCE_KIND}

    assert is_automation_source_kind(EXTERNAL_TRIGGER_SOURCE_KIND)
    assert source_kind_bypasses_coalescing(EXTERNAL_TRIGGER_SOURCE_KIND)
    assert source_kind_allows_trusted_original_sender(EXTERNAL_TRIGGER_SOURCE_KIND)
    assert source_kind_from_content(content) == EXTERNAL_TRIGGER_SOURCE_KIND


@pytest.mark.asyncio
async def test_execute_external_trigger_sends_to_fixed_thread_target_with_source_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Executor uses configured room/thread target and returns the Matrix delivery event ID."""
    config = _config(tmp_path)
    conversation_reader = _conversation_reader(latest_thread_event_id="$latest")
    send_and_track_message = AsyncMock(
        return_value=DeliveredMatrixEvent(event_id="$matrix-event", content_sent={}),
    )
    monkeypatch.setattr("mindroom.external_triggers.executor.send_matrix_message", send_and_track_message)

    event_id = await execute_external_trigger(
        client=AsyncMock(),
        snapshot=_snapshot(),
        payload=_payload(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        conversation_reader=conversation_reader,
    )

    assert event_id == "$matrix-event"
    conversation_reader.latest_thread_event_id.assert_awaited_once_with(
        room_id="!fixed:localhost",
        thread_id="$thread-root",
    )
    send_and_track_message.assert_awaited_once()
    _client, room_id, content = send_and_track_message.await_args.args
    assert room_id == "!fixed:localhost"
    assert content["m.relates_to"]["event_id"] == "$thread-root"
    assert content["m.relates_to"]["m.in_reply_to"]["event_id"] == "$latest"
    assert content[SOURCE_KIND_KEY] == EXTERNAL_TRIGGER_SOURCE_KIND
    assert content[ORIGINAL_SENDER_KEY] == "@owner:localhost"
    assert PER_FIRE_THREAD_ROOT_KEY not in content
    assert content["io.mindroom.external_trigger.id"] == "campground"
    assert content["io.mindroom.external_trigger.kind"] == "campground.availability"
    assert content["io.mindroom.external_trigger.event_id"] == "availability-42"


@pytest.mark.asyncio
async def test_execute_external_trigger_resolves_configured_room_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Executor resolves authored room keys before thread lookup and Matrix send."""
    config = _config(tmp_path)
    runtime_paths = runtime_paths_for(config)
    state = MatrixState.load(runtime_paths)
    state.add_room("lobby", "!resolved:localhost", "#lobby:localhost", "Lobby")
    save_matrix_state(state, runtime_paths)
    conversation_reader = _conversation_reader(latest_thread_event_id="$latest")
    send_and_track_message = AsyncMock(
        return_value=DeliveredMatrixEvent(event_id="$matrix-event", content_sent={}),
    )
    monkeypatch.setattr("mindroom.external_triggers.executor.send_matrix_message", send_and_track_message)

    await execute_external_trigger(
        client=AsyncMock(),
        snapshot=_snapshot(room_id="lobby", resolved_room_id="!resolved:localhost"),
        payload=_payload(),
        config=config,
        runtime_paths=runtime_paths,
        conversation_reader=conversation_reader,
    )

    conversation_reader.latest_thread_event_id.assert_awaited_once_with(
        room_id="!resolved:localhost",
        thread_id="$thread-root",
    )
    assert send_and_track_message.await_args.args[1] == "!resolved:localhost"


@pytest.mark.asyncio
async def test_execute_external_trigger_only_parses_configured_target_mention(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Payload-controlled @ text must not wake agents other than the configured target."""
    config = _config(tmp_path)
    runtime_paths = runtime_paths_for(config)
    registry = entity_identity_registry(config, runtime_paths)
    send_and_track_message = AsyncMock(
        return_value=DeliveredMatrixEvent(event_id="$matrix-event", content_sent={}),
    )
    monkeypatch.setattr("mindroom.external_triggers.executor.send_matrix_message", send_and_track_message)

    await execute_external_trigger(
        client=AsyncMock(),
        snapshot=_snapshot(),
        payload=_payload_with_payload_controlled_mentions(),
        config=config,
        runtime_paths=runtime_paths,
        conversation_reader=_conversation_reader(),
    )

    content: dict[str, Any] = send_and_track_message.await_args.args[2]
    mentioned_user_ids = content["m.mentions"]["user_ids"]
    assert mentioned_user_ids == [registry.current_id("research").full_id]
    assert registry.current_id("ops").full_id not in mentioned_user_ids
    assert "@ops" in content["body"]
    assert "@ops" in content["formatted_body"]
    assert "(at)ops" not in content["body"]
    assert "(at)ops" not in content["formatted_body"]


@pytest.mark.asyncio
async def test_execute_external_trigger_private_target_preserves_owner_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Private target dispatch should mention the private account but preserve external owner metadata."""
    config = _config(tmp_path)
    config.agents["research"].private = AgentPrivateConfig(per="user", root="research_data")
    runtime_paths = runtime_paths_for(config)
    send_and_track_message = AsyncMock(
        return_value=DeliveredMatrixEvent(event_id="$matrix-event", content_sent={}),
    )
    monkeypatch.setattr("mindroom.external_triggers.executor.send_matrix_message", send_and_track_message)

    event_id = await execute_external_trigger(
        client=AsyncMock(),
        snapshot=_snapshot(),
        payload=_payload(),
        config=config,
        runtime_paths=runtime_paths,
        conversation_reader=_conversation_reader(),
    )

    assert event_id == "$matrix-event"
    content: dict[str, Any] = send_and_track_message.await_args.args[2]
    assert content[SOURCE_KIND_KEY] == EXTERNAL_TRIGGER_SOURCE_KIND
    assert content[ORIGINAL_SENDER_KEY] == "@owner:localhost"
    assert content["m.mentions"]["user_ids"] == [current_entity_id("research", runtime_paths).full_id]


@pytest.mark.asyncio
async def test_execute_external_trigger_target_mention_ignores_unprepared_unrelated_entity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Delivery should not resolve every configured entity when mentioning the exact target."""
    config = _config_with_unprepared_stale_agent(tmp_path)
    runtime_paths = runtime_paths_for(config)
    with pytest.raises(MissingManagedEntityAccountError, match="mindtest"):
        entity_identity_registry(config, runtime_paths)
    send_and_track_message = AsyncMock(
        return_value=DeliveredMatrixEvent(event_id="$matrix-event", content_sent={}),
    )
    monkeypatch.setattr("mindroom.external_triggers.executor.send_matrix_message", send_and_track_message)

    event_id = await execute_external_trigger(
        client=AsyncMock(),
        snapshot=_snapshot(),
        payload=_payload(),
        config=config,
        runtime_paths=runtime_paths,
        conversation_reader=_conversation_reader(),
    )

    assert event_id == "$matrix-event"
    content: dict[str, Any] = send_and_track_message.await_args.args[2]
    assert content["m.mentions"]["user_ids"] == [current_entity_id("research", runtime_paths).full_id]
    assert "mindtest" not in content["body"]
    assert "mindtest" not in content["formatted_body"]


@pytest.mark.asyncio
async def test_execute_external_trigger_new_thread_sends_room_message_without_thread_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """new_thread external triggers avoid thread lookup."""
    config = _config(tmp_path)
    conversation_reader = _conversation_reader()
    send_and_track_message = AsyncMock(
        return_value=DeliveredMatrixEvent(event_id="$new-thread-event", content_sent={}),
    )
    monkeypatch.setattr("mindroom.external_triggers.executor.send_matrix_message", send_and_track_message)

    event_id = await execute_external_trigger(
        client=AsyncMock(),
        snapshot=_snapshot(new_thread=True, thread_id=None),
        payload=_payload(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        conversation_reader=conversation_reader,
    )

    assert event_id == "$new-thread-event"
    conversation_reader.latest_thread_event_id.assert_not_awaited()
    send_and_track_message.assert_awaited_once()
    content: dict[str, Any] = send_and_track_message.await_args.args[2]
    assert "m.relates_to" not in content
    assert content[SOURCE_KIND_KEY] == EXTERNAL_TRIGGER_SOURCE_KIND
    assert content[PER_FIRE_THREAD_ROOT_KEY] is True


@pytest.mark.asyncio
async def test_execute_external_trigger_continues_recorded_thread_instead_of_new_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A continued thread key posts into the earlier Matrix thread and is not a per-fire root."""
    config = _config(tmp_path)
    conversation_reader = _conversation_reader(latest_thread_event_id="$latest-in-thread")
    send_and_track_message = AsyncMock(
        return_value=DeliveredMatrixEvent(event_id="$continued-event", content_sent={}),
    )
    monkeypatch.setattr("mindroom.external_triggers.executor.send_matrix_message", send_and_track_message)

    event_id = await execute_external_trigger(
        client=AsyncMock(),
        snapshot=_snapshot(new_thread=True, thread_id=None),
        payload=_payload(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        conversation_reader=conversation_reader,
        continue_thread_event_id="$first-root",
    )

    assert event_id == "$continued-event"
    conversation_reader.latest_thread_event_id.assert_awaited_once_with(
        room_id="!fixed:localhost",
        thread_id="$first-root",
    )
    content: dict[str, Any] = send_and_track_message.await_args.args[2]
    assert content["m.relates_to"]["event_id"] == "$first-root"
    assert content["m.relates_to"]["m.in_reply_to"]["event_id"] == "$latest-in-thread"
    assert PER_FIRE_THREAD_ROOT_KEY not in content
    assert content[SOURCE_KIND_KEY] == EXTERNAL_TRIGGER_SOURCE_KIND


@pytest.mark.asyncio
async def test_execute_external_trigger_reopen_on_fire_ordering_skips_and_resilience(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Authenticated direct deliveries record an unrestricted reopen before sending, when applicable."""
    config = _config(tmp_path)
    runtime_paths = runtime_paths_for(config)
    client = AsyncMock()
    events_order: list[str] = []
    receipts: dict[str, tuple[str, ...]] = {}
    client.room_put_state.return_value = nio.RoomPutStateResponse("$removal", "!fixed:localhost")

    @asynccontextmanager
    async def track_removal(room_id: str, turn_restrictions: TurnRestrictions) -> AsyncIterator[TagRemovalCallback]:
        assert room_id == "!fixed:localhost"

        async def record(event_id: str, thread_root_id: str, tag: str) -> None:
            assert thread_root_id in {"$thread-root", "$first-root"}
            assert tag == "resolved"
            receipts[event_id] = tuple(sorted(turn_restrictions.denied))

        yield record

    tracker = create_autospec(TagRemovalTracker, instance=True)
    tracker.track_tag_removal.side_effect = track_removal

    async def fake_reopen(
        reopen_client: object,
        room_id: str,
        thread_root_id: str,
        *,
        requester_user_id: str | None = None,
        tag_removal_tracker: TagRemovalTracker | None = None,
        turn_restrictions: TurnRestrictions = UNRESTRICTED,
    ) -> bool:
        assert (reopen_client, room_id, requester_user_id) == (client, "!fixed:localhost", "@owner:localhost")
        put_state = build_hook_room_state_putter(
            client,
            tag_removal_tracker=tag_removal_tracker,
            turn_restrictions=turn_restrictions,
        )
        assert await put_state(room_id, THREAD_TAGS_EVENT_TYPE, json.dumps([thread_root_id, "resolved"]), {})
        events_order.append(f"reopen:{thread_root_id}")
        return True

    async def fake_send(
        _client: object,
        _room_id: str,
        content: dict[str, object],
        *,
        provenance: OutboundProvenance,
    ) -> DeliveredMatrixEvent:
        assert provenance.restrictions == UNRESTRICTED
        events_order.append("send")
        return DeliveredMatrixEvent(event_id="$delivered", content_sent=content)

    async def run(snapshot: TriggerDeliverySnapshot, *, continue_thread: str | None = None) -> str | None:
        events_order.clear()
        receipts.clear()
        tracker.track_tag_removal.reset_mock()
        return await execute_external_trigger(
            client=client,
            snapshot=snapshot,
            payload=_payload(),
            config=config,
            runtime_paths=runtime_paths,
            conversation_reader=_conversation_reader(),
            tag_removal_tracker=tracker,
            continue_thread_event_id=continue_thread,
        )

    monkeypatch.setattr("mindroom.external_triggers.executor.reopen_thread_if_resolved", fake_reopen)
    monkeypatch.setattr("mindroom.external_triggers.executor.send_matrix_message", fake_send)

    assert await run(_snapshot(thread_id="$thread-root", reopen_on_fire=True)) == "$delivered"
    assert events_order == ["reopen:$thread-root", "send"]
    assert receipts == {"$removal": ()}

    await run(_snapshot(new_thread=True, thread_id=None, reopen_on_fire=True), continue_thread="$first-root")
    assert events_order == ["reopen:$first-root", "send"]
    assert receipts == {"$removal": ()}

    for snap in (
        _snapshot(thread_id=None, new_thread=False, reopen_on_fire=True),
        _snapshot(thread_id=None, new_thread=True, reopen_on_fire=True),
        _snapshot(thread_id="$thread-root", new_thread=False, reopen_on_fire=False),
    ):
        await run(snap)
        assert events_order == ["send"]
        tracker.track_tag_removal.assert_not_called()

    monkeypatch.setattr(
        "mindroom.external_triggers.executor.reopen_thread_if_resolved",
        AsyncMock(side_effect=ThreadTagsPermissionError("insufficient power level")),
    )
    with capture_logs() as logs:
        assert await run(_snapshot(thread_id="$thread-root", reopen_on_fire=True)) == "$delivered"
    assert events_order == ["send"]
    assert any(entry.get("log_level") == "warning" and entry.get("thread_id") == "$thread-root" for entry in logs)

    monkeypatch.setattr(
        "mindroom.external_triggers.executor.reopen_thread_if_resolved",
        AsyncMock(side_effect=asyncio.CancelledError),
    )
    with pytest.raises(asyncio.CancelledError):
        await run(_snapshot(thread_id="$thread-root", reopen_on_fire=True))
    assert events_order == []


@pytest.mark.asyncio
@pytest.mark.parametrize("new_thread", [False, True], ids=["fixed-thread", "per-fire"])
@pytest.mark.parametrize(
    ("status", "error_code", "detail", "expected_fields"),
    [
        (
            "failed",
            "heartbeat_missed",
            "No heartbeat yet.",
            {"error_code": "heartbeat_missed", "detail": "No heartbeat yet."},
        ),
        ("recovered", "", "", {}),
    ],
    ids=["failed", "recovered"],
)
async def test_heartbeat_notice_does_not_reopen_thread(
    monkeypatch: pytest.MonkeyPatch,
    new_thread: bool,
    status: Literal["failed", "recovered"],
    error_code: str,
    detail: str,
    expected_fields: dict[str, str],
) -> None:
    """Notices never generate tag transitions, even when normal deliveries reopen the thread."""
    snapshot = _snapshot(
        room_id="campground",
        resolved_room_id="!fixed:localhost",
        new_thread=new_thread,
        thread_id=None if new_thread else "$thread-root",
        reopen_on_fire=True,
    )
    client, reader = AsyncMock(), _conversation_reader()
    reopen = AsyncMock()
    send = AsyncMock(return_value=DeliveredMatrixEvent(event_id="$notice", content_sent={}))
    monkeypatch.setattr("mindroom.external_triggers.executor.send_matrix_message", send)
    monkeypatch.setattr("mindroom.external_triggers.executor.reopen_thread_if_resolved", reopen)

    event_id = await post_external_trigger_notice(
        client=client,
        snapshot=snapshot,
        text="Still waiting.",
        status=status,
        error_code=error_code,
        detail=detail,
        conversation_reader=reader,
        transaction_id="heartbeat-tx",
    )
    assert event_id == "$notice"
    reopen.assert_not_awaited()
    assert send.await_args is not None
    assert send.await_args.args[:2] == (client, "!fixed:localhost")
    assert send.await_args.kwargs == {"transaction_id": "heartbeat-tx", "provenance": SYSTEM_OUTPUT}
    content = send.await_args.args[2]
    assert content[SOURCE_KIND_KEY] == "trigger_health"
    assert content["io.mindroom.trigger_health"] == {
        "status": status,
        "trigger_id": snapshot.trigger_id,
        **expected_fields,
    }
    assert source_kind_from_content(content) is None
    assert PER_FIRE_THREAD_ROOT_KEY not in content
    if new_thread:
        reader.latest_thread_event_id.assert_not_awaited()
        assert "m.relates_to" not in content
    else:
        assert content["m.relates_to"]["event_id"] == "$thread-root"
