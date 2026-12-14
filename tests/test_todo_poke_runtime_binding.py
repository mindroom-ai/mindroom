"""Todo poke runtime coordinator tests."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, call, patch

import nio
import pytest

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.authorization import ReplyMembershipPendingError
from mindroom.bot_runtime_view import BotRuntimeState
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.matrix import MindRoomUserConfig
from mindroom.constants import (
    AGENT_AUTHORED_KEY,
    HOOK_SOURCE_KEY,
    ORIGINAL_SENDER_KEY,
    SOURCE_KIND_KEY,
    TURN_RESTRICTIONS_KEY,
)
from mindroom.custom_tools.todo import TodoTools
from mindroom.custom_tools.todo_poke import (
    ThreadHumanActivity,
    TodoPokeDeliveryUnavailableError,
    TodoPokeDeps,
    TodoPokePolicy,
    TodoPokeRequesterKind,
    TodoPokeWorker,
    _scan_todo_pokes,
)
from mindroom.custom_tools.todo_state import state_root as todo_state_root
from mindroom.custom_tools.todo_state import todo_item, todos_path
from mindroom.entity_resolution import MissingManagedEntityAccountError
from mindroom.event_journal.models import ConversationCursor, ConversationPage, RefreshRequest, VisibleMessage
from mindroom.hooks.sender import send_hook_message
from mindroom.ingress_validation import IngressValidator, IngressValidatorDeps
from mindroom.logging_config import get_logger
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
from mindroom.matrix.event_types import POLL_START_EVENT_TYPES
from mindroom.matrix.large_messages import prepare_large_message
from mindroom.matrix.provenance import stamped
from mindroom.matrix_content_keys import TODO_POKE_CONTENT_KEY
from mindroom.message_target import MessageTarget
from mindroom.orchestration.todo_poke_runtime import TodoPokeRuntimeCoordinator
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.requester_identity import mindroom_user_id
from mindroom.scheduling.tasks import ScheduledWorkflow
from mindroom.thread_tags import RESOLVED_THREAD_TAG, SNOOZED_THREAD_TAG, THREAD_TAGS_EVENT_TYPE
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_policy import TurnPolicy
from mindroom.turn_record import TurnRecord
from mindroom.turn_restrictions import (
    _MALFORMED_TURN_RESTRICTIONS,
    AUTOMATION_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    GitHubPRScope,
    TurnRestrictions,
)
from tests.authorization_helpers import make_test_tool_runtime_context, make_test_turn_policy_deps
from tests.identity_helpers import entity_ids
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.scheduling_helpers import (
    SCHEDULE_WRITER_ID,
    schedule_runtime_paths,
    scheduled_task_state_event,
    serve_full_room_state,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path
    from typing import IO, Any

    from mindroom.bot import AgentBot
    from mindroom.constants import RuntimePaths


def _config(tmp_path: Path) -> Config:
    runtime_paths = test_runtime_paths(tmp_path)
    return bind_runtime_paths(
        Config(
            agents={"code": AgentConfig(display_name="Code")},
            teams={
                "dev": TeamConfig(
                    display_name="Dev",
                    role="Develop",
                    agents=["code"],
                ),
            },
        ),
        runtime_paths=runtime_paths,
    )


def _restricted_config(tmp_path: Path) -> Config:
    """Return a config where only `@alice` may address the `secret` agent."""
    return bind_runtime_paths(
        Config(
            agents={
                "code": AgentConfig(display_name="Code", rooms=["!room:localhost"]),
                "secret": AgentConfig(
                    display_name="Secret",
                    rooms=["!room:localhost"],
                    access=ResponderAccessConfig(users=["@alice:localhost"]),
                ),
            },
            bot_accounts=["@bridge:localhost"],
            mindroom_user=MindRoomUserConfig(),
        ),
        runtime_paths=test_runtime_paths(tmp_path),
    )


def _coordinator(
    runtime_paths: RuntimePaths,
    config: Config,
    bots: dict[str, AgentBot],
) -> TodoPokeRuntimeCoordinator:
    return TodoPokeRuntimeCoordinator(
        runtime_paths=runtime_paths,
        config_provider=lambda: config,
        bot_provider=bots.get,
        agent_reply_memberships=AgentReplyMembershipIndex(),
    )


def _client(
    *joined_room_ids: str,
    cached_room_ids: tuple[str, ...] | None = None,
) -> MagicMock:
    client = MagicMock()
    cached_ids = joined_room_ids if cached_room_ids is None else cached_room_ids
    client.rooms = {room_id: MagicMock() for room_id in cached_ids}
    client.joined_rooms = AsyncMock(
        return_value=nio.JoinedRoomsResponse(rooms=list(joined_room_ids)),
    )
    client.room_get_state = AsyncMock(return_value=nio.RoomGetStateResponse(events=[], room_id="!room:localhost"))
    return client


def _bot(**overrides: object) -> MagicMock:
    bot = MagicMock()
    bot.running = overrides.get("running", True)
    bot.first_sync_complete = overrides.get("first_sync_complete", True)
    if "client" in overrides:
        bot.client = overrides["client"]
    else:
        bot.client = _client("!room:localhost")
    bot.in_flight_response_count = overrides.get("in_flight_response_count", 0)
    return bot


def test_idle_check_includes_direct_and_running_team_bots(tmp_path: Path) -> None:
    """Direct activity or activity in any running member team makes the agent busy."""
    direct_bot = _bot()
    team_bot = _bot()
    coordinator = _coordinator(
        test_runtime_paths(tmp_path),
        _config(tmp_path),
        {"code": direct_bot, "dev": team_bot},
    )

    assert coordinator._agent_is_idle("code") is True

    direct_bot.in_flight_response_count = 1
    assert coordinator._agent_is_idle("code") is False

    direct_bot.in_flight_response_count = 0
    team_bot.in_flight_response_count = 1
    assert coordinator._agent_is_idle("code") is False

    team_bot.running = False
    assert coordinator._agent_is_idle("code") is True
    assert coordinator._agent_is_idle("removed") is False


@pytest.mark.asyncio
async def test_assigned_agent_query_and_send_wiring(tmp_path: Path) -> None:
    """Todo poke I/O uses the assigned agent that owns membership in the target room."""
    router_bot = _bot()
    router_bot.hook_context.send_message = AsyncMock(return_value="$event")
    agent_bot = _bot()
    agent_bot.hook_context.send_message = AsyncMock(return_value="$event")
    coordinator = _coordinator(
        test_runtime_paths(tmp_path),
        _config(tmp_path),
        {"router": router_bot, "code": agent_bot},
    )

    with patch(
        "mindroom.orchestration.todo_poke_runtime.mindroom_user_id",
        return_value="@mindroom_user:localhost",
    ):
        suppressed = await coordinator._suppressed_threads_query("!room:localhost", ("code",))
        event_id = await coordinator._send_poke(
            "code",
            "!room:localhost",
            "@code Todo work is ready.",
            "$thread",
            None,
        )

    assert suppressed == frozenset()
    agent_bot.client.room_get_state.assert_awaited_once_with("!room:localhost")
    router_bot.client.room_get_state.assert_not_awaited()
    assert event_id == "$event"
    agent_bot.hook_context.send_message.assert_awaited_once_with(
        "!room:localhost",
        "@code Todo work is ready.",
        "$thread",
        "todo_poke",
        {ORIGINAL_SENDER_KEY: "@mindroom_user:localhost"},
        trigger_dispatch=True,
        provenance=None,
    )
    router_bot.hook_context.send_message.assert_not_awaited()

    metadata = {
        "version": 1,
        "assigned_agent": "code",
        "items": [{"id": "t1", "title": "Ship fix", "priority": "high"}],
        "total_count": 1,
    }
    body = (
        "@code **1 todo ready** — continue with this actionable item "
        "(mark blocked items `waiting`; unchanged items won't be poked again until they change or a human replies):\n"
        "- Ship fix — High · `t1`"
    )
    agent_bot.hook_context.send_message.reset_mock()
    await coordinator._send_poke(
        "code",
        "!room:localhost",
        body,
        "$thread",
        "@alice:localhost",
        metadata,
    )

    agent_bot.hook_context.send_message.assert_awaited_once_with(
        "!room:localhost",
        body,
        "$thread",
        "todo_poke",
        {ORIGINAL_SENDER_KEY: "@alice:localhost", TODO_POKE_CONTENT_KEY: metadata},
        trigger_dispatch=True,
        provenance=None,
    )

    agent_bot.hook_context.send_message.reset_mock()
    with patch("mindroom.orchestration.todo_poke_runtime.mindroom_user_id", return_value=None):
        await coordinator._send_poke(
            "code",
            "!room:localhost",
            body,
            "$thread",
            None,
            metadata,
        )

    agent_bot.hook_context.send_message.assert_awaited_once_with(
        "!room:localhost",
        body,
        "$thread",
        "todo_poke",
        {TODO_POKE_CONTENT_KEY: metadata},
        trigger_dispatch=True,
        provenance=None,
    )


@pytest.mark.asyncio
async def test_oversized_todo_poke_offloads_metadata_to_long_text_sidecar(tmp_path: Path) -> None:
    """Oversized pokes offload io.mindroom.todo_poke to the sidecar so the preview fits Matrix limits."""
    config = _config(tmp_path)
    runtime_paths = runtime_paths_for(config)
    sent_contents: list[dict[str, Any]] = []

    async def send_message_result(
        _client: object,
        _room_id: str,
        content: dict[str, Any],
        **_kwargs: object,
    ) -> DeliveredMatrixEvent:
        sent_contents.append(content)
        return DeliveredMatrixEvent(event_id="$poke-large", content_sent=content)

    agent_bot = _bot()
    conversation_reader = make_conversation_reader_mock()
    conversation_reader.latest_thread_event_id = AsyncMock(return_value="$latest")
    agent_bot.hook_context.send_message = partial(
        send_hook_message,
        MagicMock(),
        config,
        runtime_paths,
        conversation_reader=conversation_reader,
    )
    coordinator = _coordinator(runtime_paths, config, {"code": agent_bot})
    large_items = [
        {"id": f"t{index}", "title": f"Task {index} " + ("x" * 12_500), "priority": "high"} for index in range(1, 6)
    ]
    poke_metadata = {
        "version": 1,
        "assigned_agent": "code",
        "items": large_items,
        "total_count": 5,
    }
    body = "\n".join(
        [
            "@code **5 todos ready** — continue with these actionable items:",
            *(f"- {item['title']} — High · `{item['id']}`" for item in large_items),
        ],
    )
    with patch("mindroom.matrix.client_delivery.send_message_result", new=send_message_result):
        await coordinator._send_poke("code", "!room:localhost", body, "$thread", "@alice:localhost", poke_metadata)

    uploaded: list[bytes] = []

    class _UploadClient:
        olm = None
        user_id = "@mindroom_code:localhost"
        device_id = "DEVICE"

        async def upload(
            self,
            *,
            data_provider: Callable[[object, object], IO[bytes]],
            **_kwargs: object,
        ) -> tuple[nio.UploadResponse, None]:
            uploaded.append(data_provider(None, None).read())
            return nio.UploadResponse("mxc://localhost/todo-poke-sidecar"), None

    preview = await prepare_large_message(
        _UploadClient(),
        "!room:localhost",
        sent_contents[0],
        room_encrypted=False,
    )
    assert "io.mindroom.long_text" in preview
    assert TODO_POKE_CONTENT_KEY not in preview
    assert preview[HOOK_SOURCE_KEY] == "todo_poke"
    assert preview[SOURCE_KIND_KEY] == "hook_dispatch"
    assert preview[ORIGINAL_SENDER_KEY] == "@alice:localhost"
    assert len(uploaded) == 1
    sidecar = json.loads(uploaded[0].decode("utf-8"))
    assert sidecar[TODO_POKE_CONTENT_KEY] == poke_metadata


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_requester_kind_follows_current_config(tmp_path: Path) -> None:
    """Allowed humans keep their identity, admitted MindRoom accounts run as the assignee, and others are refused."""
    config = _restricted_config(tmp_path)
    runtime_paths = runtime_paths_for(config)
    ids = entity_ids(config, runtime_paths)
    coordinator = _coordinator(runtime_paths, config, {})

    def kind(requester_id: str | None, agent_name: str = "secret") -> TodoPokeRequesterKind:
        assert requester_id is not None
        return coordinator._requester_kind(requester_id, agent_name, "!room:localhost")

    assert kind("@alice:localhost") is TodoPokeRequesterKind.HUMAN
    # A human the assignee no longer replies to would only have the poke ignored at ingress.
    assert kind("@mallory:localhost") is TodoPokeRequesterKind.REFUSED
    assert kind("@alice:localhost", "removed") is TodoPokeRequesterKind.REFUSED
    assert kind(ids["secret"].full_id) is TodoPokeRequesterKind.INTERNAL
    # Work another agent recorded with no person behind it pokes only an assignee whose access admits that agent.
    assert kind(ids["code"].full_id) is TodoPokeRequesterKind.REFUSED
    assert kind(ids["router"].full_id) is TodoPokeRequesterKind.REFUSED
    assert kind(mindroom_user_id(config, runtime_paths)) is TodoPokeRequesterKind.REFUSED
    assert kind("@bridge:localhost") is TodoPokeRequesterKind.REFUSED
    config.agents["secret"].access = ResponderAccessConfig(users=["@alice:localhost", ids["code"].full_id])
    assert kind(ids["code"].full_id) is TodoPokeRequesterKind.INTERNAL

    with (
        patch(
            "mindroom.orchestration.todo_poke_runtime.current_internal_sender_ids",
            side_effect=MissingManagedEntityAccountError("not prepared"),
        ),
        pytest.raises(TodoPokeDeliveryUnavailableError),
    ):
        kind("@alice:localhost")


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_scan_waits_for_pending_membership_without_pruning_human_record(tmp_path: Path) -> None:
    """An unresolved membership grant is no refusal, so the human's dedup record survives until it resolves."""
    config = bind_runtime_paths(
        Config(
            agents={
                "shared": AgentConfig(
                    display_name="Shared",
                    rooms=["!room:localhost"],
                    access=ResponderAccessConfig(current_room_members=True),
                ),
            },
        ),
        runtime_paths=test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    entity_ids(config, runtime_paths)
    # A fresh index has not yet loaded the room's members, as after a restart or a membership invalidation.
    coordinator = _coordinator(runtime_paths, config, {})
    todo_root = todo_state_root(runtime_paths)
    thread_path = todo_root / "threads" / "scope" / "todos.json"
    thread_path.parent.mkdir(parents=True)
    thread_path.write_text(
        json.dumps(
            {
                "room_id": "!room:localhost",
                "thread_id": "$thread",
                "items": [
                    {
                        "id": "carol",
                        "title": "Carol work",
                        "status": "open",
                        "priority": "medium",
                        "depends_on": [],
                        "assigned_agent": "shared",
                        "requester_id": "@carol:localhost",
                        "updated_at": "2026-07-18T11:50:00+00:00",
                    },
                ],
            },
        ),
        encoding="utf-8",
    )
    poke_state_path = todo_root / "poke_state.json"
    seeded_state = {
        "scopes": {
            '["shared","!room:localhost","$thread","@carol:localhost"]': {
                "last_poked_at": 0.0,
                "last_fingerprint": "exhausted",
                "unchanged_repoke_count": 3,
            },
        },
    }
    poke_state_path.write_text(json.dumps(seeded_state), encoding="utf-8")
    sender = AsyncMock(return_value="$event")
    deps = TodoPokeDeps(
        state_root=todo_root,
        suppressed_threads_query=coordinator._suppressed_threads_query,
        thread_activity_query=coordinator._thread_activity_query,
        idle_check=lambda _agent_name: True,
        sender=sender,
        requester_kind=coordinator._requester_kind,
        clock=lambda: datetime.now(UTC),
    )

    assert await _scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 0

    sender.assert_not_awaited()
    assert json.loads(poke_state_path.read_text(encoding="utf-8")) == seeded_state
    with pytest.raises(TodoPokeDeliveryUnavailableError) as raised:
        coordinator._requester_kind("@carol:localhost", "shared", "!room:localhost")
    assert isinstance(raised.value.__cause__, ReplyMembershipPendingError)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("mode", ["restricted", "unrestricted", "null", "malformed"])
async def test_todo_poke_relays_file_denials(tmp_path: Path, mode: str) -> None:
    """A later scanner sends the file's monotonic denials, independently of the todo item's last editor."""
    config = _config(tmp_path)
    paths = runtime_paths_for(config)
    room, thread, requester = "!room:localhost", "$thread", "@alice:localhost"
    config.agents["code"].access = ResponderAccessConfig(users=[requester])
    bot = _bot()
    reader = make_conversation_reader_mock()
    reader.latest_thread_event_id = AsyncMock(return_value=thread)
    bot.hook_context.send_message = partial(send_hook_message, bot.client, config, paths, conversation_reader=reader)
    coordinator = _coordinator(paths, config, {"code": bot})
    ctx = make_test_tool_runtime_context(
        agent_name="code",
        target=MessageTarget.resolve(room, thread, None),
        requester_id=requester,
        client=bot.client,
        config=config,
        runtime_paths=paths,
        relations=make_relation_lookup(),
        conversation_reader=reader,
    )
    scope = GitHubPRScope("source", requester, "code", room, thread, "1" * 64)
    initial = (
        TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), scope)
        if mode == "restricted"
        else TurnRestrictions()
    )
    with tool_runtime_context(replace(ctx, turn_restrictions=initial)):
        assert "Created:" in TodoTools().todo(action="add", title="First draft")
    root = todo_state_root(paths)
    path = todos_path(root, room, thread)
    data = json.loads(path.read_text(encoding="utf-8"))
    [item] = data["items"]
    assert "turn_restrictions" not in item
    assert data.get("turn_restrictions") == initial.derived().to_dict()

    update = TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY})) if mode == "restricted" else TurnRestrictions()
    with tool_runtime_context(replace(ctx, turn_restrictions=update)):
        assert "Updated" in TodoTools().todo(action="update", todo_id=item["id"], title="Final draft")
    with tool_runtime_context(ctx):
        assert "Updated" in TodoTools().todo(action="update", todo_id=item["id"], priority="high")
    expected = TurnRestrictions.combine((initial.derived(), update)).to_dict()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data.get("turn_restrictions") == expected
    assert ("turn_restrictions" in data) is (mode == "restricted")
    if mode in {"null", "malformed"}:
        data["turn_restrictions"] = None if mode == "null" else {"denied": "invalid"}
        path.write_text(json.dumps(data), encoding="utf-8")
        expected = _MALFORMED_TURN_RESTRICTIONS.to_dict()

    send = AsyncMock(return_value=DeliveredMatrixEvent("$poke", {}))
    deps = TodoPokeDeps(
        state_root=root,
        suppressed_threads_query=AsyncMock(return_value=frozenset()),
        thread_activity_query=AsyncMock(return_value=ThreadHumanActivity(None)),
        idle_check=coordinator._agent_is_idle,
        sender=coordinator._send_poke,
        requester_kind=lambda *_: TodoPokeRequesterKind.HUMAN,
        clock=lambda: datetime.now(UTC) + timedelta(minutes=10),
    )
    with patch("mindroom.hooks.sender.send_matrix_message", send):
        assert await _scan_todo_pokes(TodoPokePolicy(), deps) == 1
    wire = stamped(send.await_args.args[2], send.await_args.kwargs["provenance"])
    assert wire.get(TURN_RESTRICTIONS_KEY) == expected
    assert "Final draft" in wire["body"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_poke_applies_assignee_access_policy_to_human_requester(tmp_path: Path) -> None:
    """The assignee's ingress resolves a human poke to that human, while an internal poke stays the assignee's turn."""
    config = _restricted_config(tmp_path)
    runtime_paths = runtime_paths_for(config)
    ids = entity_ids(config, runtime_paths)
    secret_id = ids["secret"].full_id
    sent_contents: list[dict[str, Any]] = []

    async def send_message_result(
        _client: object,
        _room_id: str,
        content: dict[str, Any],
        **_kwargs: object,
    ) -> DeliveredMatrixEvent:
        sent_contents.append(content)
        return DeliveredMatrixEvent(event_id=f"$poke-{len(sent_contents)}", content_sent=content)

    agent_bot = _bot()
    agent_bot.hook_context.send_message = partial(
        send_hook_message,
        MagicMock(),
        config,
        runtime_paths,
        conversation_reader=make_conversation_reader_mock(),
    )
    coordinator = _coordinator(runtime_paths, config, {"secret": agent_bot})
    poke_metadata = {
        "version": 1,
        "assigned_agent": "secret",
        "items": [{"id": "t1", "title": "Review audit", "priority": "medium"}],
        "total_count": 1,
    }
    with patch("mindroom.matrix.client_delivery.send_message_result", new=send_message_result):
        for requester_id in ("@alice:localhost", "@mallory:localhost", None):
            await coordinator._send_poke(
                "secret",
                "!room:localhost",
                "@secret **1 todo ready** — continue with this actionable item:\n- Review audit — Medium · `t1`",
                None,
                requester_id,
                poke_metadata,
            )

    config.defaults.enable_streaming = False
    runtime = BotRuntimeState(orchestrator=ready_runtime(config, runtime_paths))
    turn_store = MagicMock()
    turn_store.is_handled = AsyncMock(return_value=False)
    turn_store.record_turn = AsyncMock()
    validator = IngressValidator(
        IngressValidatorDeps(
            runtime=runtime,
            runtime_paths=runtime_paths,
            agent_name="secret",
            matrix_id=ids["secret"],
            turn_store=turn_store,
            turn_policy=TurnPolicy(
                make_test_turn_policy_deps(
                    runtime=runtime,
                    logger=get_logger(__name__),
                    runtime_paths=runtime_paths,
                    agent_name="secret",
                    matrix_id=ids["secret"],
                    agent_reply_memberships=runtime.agent_reply_memberships,
                ),
            ),
            settle_ignored_sources=AsyncMock(),
        ),
    )
    room = nio.MatrixRoom("!room:localhost", secret_id)
    authorized_event, unauthorized_event, internal_event = (
        nio.RoomMessageText.from_dict(
            {
                "event_id": f"$poke-{index}",
                "sender": secret_id,
                "origin_server_ts": 1234567890,
                "content": content,
            },
        )
        for index, content in enumerate(sent_contents, start=1)
    )

    assert [content[ORIGINAL_SENDER_KEY] for content in sent_contents] == [
        "@alice:localhost",
        "@mallory:localhost",
        mindroom_user_id(config, runtime_paths),
    ]
    assert [content[TODO_POKE_CONTENT_KEY] for content in sent_contents] == [poke_metadata] * 3
    authorized_facts = validator.classify(authorized_event, room_id=room.room_id)
    assert authorized_facts.lane_requester_id == "@alice:localhost"
    assert await validator.precheck_event(room, authorized_event, authorized_facts)
    # A human who may not address the assignee gets no turn from the poke.
    assert not await validator.precheck_event(
        room,
        unauthorized_event,
        validator.classify(unauthorized_event, room_id=room.room_id),
    )
    internal_facts = validator.classify(internal_event, room_id=room.room_id)
    assert internal_facts.lane_requester_id == secret_id
    assert await validator.precheck_event(room, internal_event, internal_facts)
    turn_store.record_turn.assert_awaited_once_with(
        TurnRecord.create([unauthorized_event.event_id]),
        room_id=room.room_id,
    )


@pytest.mark.asyncio
async def test_one_room_snapshot_suppresses_schedules_and_lifecycle_tags(tmp_path: Path) -> None:
    """Pending work and live tags suppress using one joined client's room-state read."""
    room_id = "!room:localhost"
    now = datetime.now(UTC)
    unjoined_client = _client()
    joined_client = _client(room_id)
    workflow = ScheduledWorkflow(
        schedule_type="once",
        execute_at=now + timedelta(minutes=5),
        message="Continue",
        description="Continue",
        room_id=room_id,
        created_by="@user:localhost",
        thread_id="$scheduled",
    )

    def tag(thread_id: str, name: str, *, until: datetime | None = None) -> dict[str, object]:
        return {
            "type": THREAD_TAGS_EVENT_TYPE,
            "state_key": json.dumps([thread_id, name]),
            "event_id": f"$tag-{thread_id[1:]}",
            "sender": "@user:localhost",
            "origin_server_ts": int(now.timestamp() * 1000),
            "content": {
                "set_by": "@user:localhost",
                "set_at": now.isoformat(),
                "data": {} if until is None else {"until": until.isoformat()},
            },
        }

    serve_full_room_state(
        joined_client,
        room_id,
        [
            scheduled_task_state_event(
                "s1_abc_defghijklmno_ABC_DEFGHIJKLMNO",
                {
                    "task_id": "s1_abc_defghijklmno_ABC_DEFGHIJKLMNO",
                    "workflow": workflow.model_dump_json(),
                    "status": "pending",
                    "owner": SCHEDULE_WRITER_ID,
                    "revision": "r",
                },
                room_id=room_id,
            ),
            tag("$active", SNOOZED_THREAD_TAG, until=now + timedelta(hours=1)),
            tag("$expired", SNOOZED_THREAD_TAG, until=now),
            tag("$resolved", RESOLVED_THREAD_TAG),
            tag("$pinned", RESOLVED_THREAD_TAG),
            {
                "type": "m.room.pinned_events",
                "state_key": "",
                "event_id": "$pins",
                "sender": "@user:localhost",
                "origin_server_ts": int(now.timestamp() * 1000),
                "content": {"pinned": ["$pinned"]},
            },
        ],
    )
    coordinator = _coordinator(
        schedule_runtime_paths(tmp_path),
        _config(tmp_path),
        {"code": _bot(client=unjoined_client), "reviewer": _bot(client=joined_client)},
    )

    full_state = joined_client.room_get_state.return_value

    async def select(_client: nio.AsyncClient, room_id: str, event_types: tuple[str, ...]) -> nio.RoomGetStateResponse:
        return nio.RoomGetStateResponse([event for event in full_state.events if event["type"] in event_types], room_id)

    filtered_state = AsyncMock(side_effect=select)
    with patch.object(type(joined_client), "room_get_filtered_state", filtered_state, create=True):
        assert await coordinator._suppressed_threads_query(room_id, ("code", "reviewer")) == frozenset(
            {"$scheduled", "$active", "$resolved", "$pinned"},
        )
    filtered_state.assert_awaited_once_with(
        joined_client,
        room_id,
        ("com.mindroom.scheduled.task", "com.mindroom.scheduled.slot", THREAD_TAGS_EVENT_TYPE),
    )
    joined_client.room_get_state.assert_not_awaited()
    unjoined_client.room_get_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_skips_unjoined_todo_owner_without_using_other_candidate(tmp_path: Path) -> None:
    """Only the todo owner may transport its poke, and it must be joined."""
    unjoined_client = _client()
    joined_client = _client("!room:localhost")
    unjoined_bot = _bot(client=unjoined_client)
    unjoined_bot.hook_context.send_message = AsyncMock(return_value="$wrong")
    joined_bot = _bot(client=joined_client)
    joined_bot.hook_context.send_message = AsyncMock(return_value="$event")
    coordinator = _coordinator(
        test_runtime_paths(tmp_path),
        _config(tmp_path),
        {"code": unjoined_bot, "reviewer": joined_bot},
    )

    with (
        patch(
            "mindroom.orchestration.todo_poke_runtime.mindroom_user_id",
            return_value="@mindroom_user:localhost",
        ),
        pytest.raises(TodoPokeDeliveryUnavailableError),
    ):
        await coordinator._send_poke(
            "code",
            "!room:localhost",
            "@code Todo work is ready.",
            "$thread",
            None,
        )

    unjoined_bot.hook_context.send_message.assert_not_awaited()
    joined_bot.hook_context.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_suppressed_threads_query_rejects_stale_joined_room_cache(tmp_path: Path) -> None:
    """Cached room state must not authorize a schedule read after membership ended."""
    stale_client = _client(cached_room_ids=("!room:localhost",))
    coordinator = _coordinator(
        test_runtime_paths(tmp_path),
        _config(tmp_path),
        {"code": _bot(client=stale_client)},
    )

    assert await coordinator._suppressed_threads_query("!room:localhost", ("code",)) is None
    stale_client.room_get_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_suppressed_threads_query_continues_after_candidate_membership_probe_failure(tmp_path: Path) -> None:
    """One failed membership probe must not hide a later joined candidate."""
    failing_client = _client()
    failing_client.joined_rooms = AsyncMock(side_effect=RuntimeError("membership unavailable"))
    joined_client = _client("!room:localhost")
    coordinator = _coordinator(
        test_runtime_paths(tmp_path),
        _config(tmp_path),
        {
            "code": _bot(client=failing_client),
            "reviewer": _bot(client=joined_client),
        },
    )

    assert await coordinator._suppressed_threads_query("!room:localhost", ("code", "reviewer")) == frozenset()
    joined_client.room_get_state.assert_awaited_once_with("!room:localhost")
    failing_client.room_get_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_rejects_stale_joined_room_cache(tmp_path: Path) -> None:
    """Cached room state must not authorize delivery after membership ended."""
    stale_client = _client(cached_room_ids=("!room:localhost",))
    stale_bot = _bot(client=stale_client)
    stale_bot.hook_context.send_message = AsyncMock(return_value="$wrong")
    coordinator = _coordinator(
        test_runtime_paths(tmp_path),
        _config(tmp_path),
        {"code": stale_bot},
    )

    with pytest.raises(TodoPokeDeliveryUnavailableError):
        await coordinator._send_poke(
            "code",
            "!room:localhost",
            "@code Todo work is ready.",
            "$thread",
            None,
        )

    stale_bot.hook_context.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_maps_membership_probe_failure_to_delivery_unavailable(tmp_path: Path) -> None:
    """A failed membership probe must remain a no-attempt delivery outcome."""
    failing_client = _client()
    failing_client.joined_rooms = AsyncMock(side_effect=RuntimeError("membership unavailable"))
    failing_bot = _bot(client=failing_client)
    failing_bot.hook_context.send_message = AsyncMock(return_value="$wrong")
    coordinator = _coordinator(
        test_runtime_paths(tmp_path),
        _config(tmp_path),
        {"code": failing_bot},
    )

    with pytest.raises(TodoPokeDeliveryUnavailableError):
        await coordinator._send_poke(
            "code",
            "!room:localhost",
            "@code Todo work is ready.",
            "$thread",
            None,
        )

    failing_bot.hook_context.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_adapters_skip_when_runtime_is_unavailable(tmp_path: Path) -> None:
    """Unavailable idle, schedule, and sender adapters conservatively skip the tick."""
    coordinator = _coordinator(test_runtime_paths(tmp_path), _config(tmp_path), {})

    assert coordinator._agent_is_idle("code") is False
    assert await coordinator._suppressed_threads_query("!room:localhost", ("code",)) is None
    assert await coordinator._thread_activity_query("code", "!room:localhost", "$thread", None, 0) is None
    with pytest.raises(TodoPokeDeliveryUnavailableError):
        await coordinator._send_poke(
            "code",
            "!room:localhost",
            "@code Todo work is ready.",
            "$thread",
            None,
        )


@pytest.mark.asyncio
async def test_adapters_wait_for_first_sync(tmp_path: Path) -> None:
    """A running replacement bot cannot read its journal, query Matrix, or send before first sync."""
    config = _config(tmp_path)
    bot = _bot(running=True, first_sync_complete=False)
    bot.conversation_reader = make_conversation_reader_mock()
    bot.hook_context.send_message = AsyncMock(return_value="$poke")
    coordinator = _coordinator(runtime_paths_for(config), config, {"code": bot})
    room_id, thread_id = "!room:localhost", "$thread"

    assert await coordinator._thread_activity_query("code", room_id, thread_id, None, 0) is None
    assert await coordinator._suppressed_threads_query(room_id, ("code",)) is None
    with pytest.raises(TodoPokeDeliveryUnavailableError):
        await coordinator._send_poke("code", room_id, "@code Todo work is ready.", thread_id, None)

    bot.conversation_reader.read.assert_not_awaited()
    bot.client.joined_rooms.assert_not_awaited()
    bot.client.room_get_state.assert_not_awaited()
    bot.hook_context.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_room_state_adapter_raises_on_matrix_error(tmp_path: Path) -> None:
    """A rejected Matrix read is not a room with no suppressions."""
    client = _client("!room:localhost")
    client.room_get_state.return_value = nio.RoomGetStateError.from_dict(
        {"errcode": "M_FORBIDDEN", "error": "not in the room"},
        room_id="!room:localhost",
    )
    coordinator = _coordinator(test_runtime_paths(tmp_path), _config(tmp_path), {"code": _bot(client=client)})

    with pytest.raises(RuntimeError, match="M_FORBIDDEN not in the room"):
        await coordinator._suppressed_threads_query("!room:localhost", ("code",))


def _thread_message(event_id: str, ts: int, sender: str, **content: object) -> VisibleMessage:
    return VisibleMessage(
        logical_event_id=event_id,
        room_id="!room:localhost",
        thread_id="$thread",
        sender=sender,
        created_ts=ts,
        revision_event_id=f"{event_id}-edit",
        revision_ts=ts + 100,
        content={"msgtype": "m.text", **content},
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_thread_activity_uses_only_admitted_human_messages(tmp_path: Path) -> None:
    """Local activity ignores bots (even removed ones), automation, notices, and unauthorized humans."""
    config = _restricted_config(tmp_path)
    runtime_paths = runtime_paths_for(config)
    config.teams["retired"] = TeamConfig(display_name="Retired", role="Review", agents=["secret"])
    ids = entity_ids(config, runtime_paths)
    bot_id, retired_id = ids["secret"].full_id, ids["retired"].full_id
    del config.teams["retired"]
    alice = "@alice:localhost"
    # A removed bot would pass the access check if it were mistaken for a human.
    config.agents["secret"].access = ResponderAccessConfig(users=[alice, retired_id])
    agent_bot = _bot()
    agent_bot.conversation_reader = make_conversation_reader_mock()
    coordinator = _coordinator(runtime_paths, config, {"secret": agent_bot})

    messages = (
        _thread_message("$older", 1, alice),
        _thread_message("$poke", 2, bot_id, **{TODO_POKE_CONTENT_KEY: {}}),
        _thread_message("$human", 3, alice),
        _thread_message("$agent", 4, bot_id),
        _thread_message("$bridge", 5, "@bridge:localhost"),
        _thread_message("$unauthorized", 6, "@mallory:localhost"),
        _thread_message("$automation", 7, alice, **{AGENT_AUTHORED_KEY: True}),
        _thread_message("$notice", 8, alice, msgtype="m.notice"),
        _thread_message("$retired", 9, retired_id),
    )
    reader = agent_bot.conversation_reader
    reader.read.return_value = ConversationPage(messages, refresh_pending=(), next_cursor=None)

    assert await coordinator._thread_activity_query("secret", "!room:localhost", "$thread", "$poke", 0) == (
        ThreadHumanActivity((3, "$human"), (2, "$poke"))
    )
    reader.read.assert_awaited_once_with(
        room_id="!room:localhost",
        thread_id="$thread",
        limit=50,
        before=None,
        exclude_event_types=POLL_START_EVENT_TYPES,
    )
    reader.read_strict.assert_not_awaited()
    agent_bot.client.joined_rooms.assert_not_awaited()
    agent_bot.client.room_get_state.assert_not_awaited()

    # Mallory's latest message can no longer be classified until the membership index is ready.
    config.agents["secret"].access = ResponderAccessConfig(users=[alice], current_room_members=True)
    assert await coordinator._thread_activity_query("secret", "!room:localhost", "$thread", "$poke", 0) is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_thread_activity_pages_past_bots_to_the_delivery_boundary(tmp_path: Path) -> None:
    """Find a reply behind bots and a refresh-only page, even if the server clock lagged the send."""
    config = _restricted_config(tmp_path)
    runtime_paths = runtime_paths_for(config)
    bot_id = entity_ids(config, runtime_paths)["secret"].full_id
    agent_bot = _bot()
    agent_bot.conversation_reader = make_conversation_reader_mock()
    coordinator = _coordinator(runtime_paths, config, {"secret": agent_bot})
    room, thread = "!room:localhost", "$thread"
    since_ts_ms = 100_000
    human = _thread_message("$human", since_ts_ms - 500, "@alice:localhost")
    poke = _thread_message("$poke", since_ts_ms - 1000, bot_id)

    def page(messages: tuple[VisibleMessage, ...]) -> ConversationPage:
        oldest = messages[0]
        return ConversationPage(messages, (), ConversationCursor(oldest.created_ts, oldest.logical_event_id))

    newest = page(tuple(_thread_message(f"$bot-{ts}", ts, bot_id) for ts in range(100_100, 100_150)))
    refresh_only = ConversationPage(
        messages=(),
        refresh_pending=(RefreshRequest(room, thread, "$redacted", "$revision", 1, 1),),
        next_cursor=ConversationCursor(100_050, "$redacted"),
    )
    middle = page(tuple(_thread_message(f"$bot-{ts}", ts, bot_id) for ts in range(100_000, 100_050)))
    human_page = page((human,))
    reader = agent_bot.conversation_reader
    reader.read.side_effect = [newest, refresh_only, middle, human_page, page((poke,))]

    assert await coordinator._thread_activity_query("secret", room, thread, "$poke", since_ts_ms) == (
        ThreadHumanActivity((human.created_ts, "$human"), (poke.created_ts, "$poke"))
    )
    assert reader.read.await_args_list == [
        call(room_id=room, thread_id=thread, limit=50, before=before, exclude_event_types=POLL_START_EVENT_TYPES)
        for before in (None, newest.next_cursor, refresh_only.next_cursor, middle.next_cursor, human_page.next_cursor)
    ]
    reader.read_strict.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_first_poke_waits_for_human_reply_behind_bot_messages(tmp_path: Path) -> None:
    """The first scan covers the quiet window even when bots fill the newest page."""
    config = _restricted_config(tmp_path)
    runtime_paths = runtime_paths_for(config)
    bot_id = entity_ids(config, runtime_paths)["secret"].full_id
    agent_bot = _bot()
    reader = agent_bot.conversation_reader = make_conversation_reader_mock()
    coordinator = _coordinator(runtime_paths, config, {"secret": agent_bot})
    room_id, thread_id = "!room:localhost", "$thread"
    requester = "@alice:localhost"
    now = datetime(2026, 7, 18, 12, tzinfo=UTC)
    human_at = now - timedelta(seconds=30)
    ts_ms = int(human_at.timestamp() * 1000)
    human = _thread_message("$human", ts_ms, requester)
    bots = tuple(_thread_message(f"$bot-{i}", ts_ms + i, bot_id) for i in range(1, 52))
    before = ConversationCursor(bots[1].created_ts, bots[1].logical_event_id)
    newest = ConversationPage(bots[1:], (), before)
    older = ConversationPage((human, bots[0]), (), None)
    reader.read.side_effect = [newest, older, newest, older]

    todo_root = todo_state_root(runtime_paths)
    path = todos_path(todo_root, room_id, thread_id)
    path.parent.mkdir(parents=True)
    item = todo_item(
        "ready",
        "Work",
        priority="medium",
        depends_on=[],
        assigned_agent="secret",
        requester_id=requester,
        now=(now - timedelta(minutes=10)).isoformat(),
    )
    path.write_text(json.dumps({"room_id": room_id, "thread_id": thread_id, "items": [item]}), encoding="utf-8")
    sender = AsyncMock(return_value="$poke")
    deps = TodoPokeDeps(
        state_root=todo_root,
        suppressed_threads_query=coordinator._suppressed_threads_query,
        thread_activity_query=coordinator._thread_activity_query,
        idle_check=coordinator._agent_is_idle,
        sender=sender,
        requester_kind=coordinator._requester_kind,
        clock=lambda: now,
    )
    policy = TodoPokePolicy(quiet_seconds=60)

    assert await _scan_todo_pokes(policy, deps) == 0
    assert reader.read.await_args_list == [
        call(room_id=room_id, thread_id=thread_id, limit=50, before=cursor, exclude_event_types=POLL_START_EVENT_TYPES)
        for cursor in (None, before)
    ]
    sender.assert_not_awaited()
    now = human_at + timedelta(seconds=policy.quiet_seconds)
    assert await _scan_todo_pokes(policy, deps) == 1
    sender.assert_awaited_once()


@pytest.fixture
def started_workers() -> Iterator[list[TodoPokeWorker]]:
    """Record each worker the coordinator runs, idling until it is asked to stop."""
    workers: list[TodoPokeWorker] = []

    async def run(worker: TodoPokeWorker) -> None:
        workers.append(worker)
        await worker._stop_event.wait()

    with patch.object(TodoPokeWorker, "run", run):
        yield workers


async def _until_started(workers: list[TodoPokeWorker], count: int = 1) -> None:
    for _ in range(500):
        if len(workers) >= count:
            return
        await asyncio.sleep(0.01)
    msg = "worker did not start"
    raise AssertionError(msg)


@pytest.mark.asyncio
async def test_sync_wires_coordinator_adapters_into_worker(
    tmp_path: Path,
    started_workers: list[TodoPokeWorker],
) -> None:
    """The composition seam installs the real activity, suppression, and delivery adapters."""
    config = _config(tmp_path)
    coordinator = _coordinator(test_runtime_paths(tmp_path), config, {})

    await coordinator.sync(config)
    try:
        await _until_started(started_workers)
        worker = started_workers[0]
        assert worker.deps.idle_check == coordinator._agent_is_idle
        assert worker.deps.suppressed_threads_query == coordinator._suppressed_threads_query
        assert worker.deps.thread_activity_query == coordinator._thread_activity_query
        assert worker.deps.sender == coordinator._send_poke
        assert worker.deps.requester_kind == coordinator._requester_kind
    finally:
        await coordinator.stop()


@pytest.mark.asyncio
async def test_worker_lifecycle_survives_reload_and_stops(
    tmp_path: Path,
    started_workers: list[TodoPokeWorker],
) -> None:
    """Sync starts one worker, keeps it on reload, and stops it."""
    config = _config(tmp_path)
    coordinator = _coordinator(test_runtime_paths(tmp_path), config, {})

    await coordinator.sync(config)
    await _until_started(started_workers)
    await coordinator.sync(config)
    await coordinator.stop()

    assert len(started_workers) == 1
    assert started_workers[0]._stop_event.is_set()
    assert not coordinator._loop.running


@pytest.mark.asyncio
async def test_stop_lets_the_scan_in_progress_finish(tmp_path: Path) -> None:
    """Stopping asks the worker to stop and waits for its current scan, so a poke it sends is recorded."""
    config = _config(tmp_path)
    coordinator = _coordinator(test_runtime_paths(tmp_path), config, {})
    workers: list[TodoPokeWorker] = []
    release_scan = asyncio.Event()
    scan_completed = False

    async def run(worker: TodoPokeWorker) -> None:
        nonlocal scan_completed
        workers.append(worker)
        await release_scan.wait()
        scan_completed = True

    with patch.object(TodoPokeWorker, "run", run):
        await coordinator.sync(config)
        await _until_started(workers)
        stopping = asyncio.create_task(coordinator.stop())
        await asyncio.wait_for(workers[0]._stop_event.wait(), timeout=5)
        assert not stopping.done()

        release_scan.set()
        await asyncio.wait_for(stopping, timeout=5)

    assert scan_completed


@pytest.mark.asyncio
async def test_sync_leaves_worker_stopped_when_disabled(
    tmp_path: Path,
    started_workers: list[TodoPokeWorker],
) -> None:
    """A zero runtime interval stops a running worker and starts none."""
    config = _config(tmp_path)
    coordinator = _coordinator(test_runtime_paths(tmp_path), config, {})
    await coordinator.sync(config)
    await _until_started(started_workers)

    coordinator.runtime_paths = replace(
        coordinator.runtime_paths,
        process_env={"MINDROOM_TODO_POKE_INTERVAL_SECONDS": "0"},
    )
    await coordinator.sync(config)

    assert started_workers[0]._stop_event.is_set()
    assert not coordinator._loop.running


def test_orchestrator_composes_live_coordinator_providers(tmp_path: Path) -> None:
    """Orchestrator wiring must expose live config and bot state to the coordinator."""
    config = _config(tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths=test_runtime_paths(tmp_path), config=config)
    coordinator = orchestrator._todo_poke_runtime

    assert coordinator.runtime_paths is orchestrator.runtime_paths
    assert coordinator.config_provider() is config

    published = _config(tmp_path)
    orchestrator.config = published
    assert coordinator.config_provider() is published

    sentinel = _bot()
    orchestrator.fleet.add("code", sentinel)
    assert coordinator.bot_provider("code") is sentinel
    assert coordinator.bot_provider("missing") is None
    assert coordinator.agent_reply_memberships is orchestrator.agent_reply_memberships
