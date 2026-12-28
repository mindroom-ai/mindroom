"""Structured operations through the existing command handler."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from datetime import UTC, datetime
from typing import TYPE_CHECKING, TypedDict
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
from aiohttp import web

from mindroom import model_selection
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.budgets.monitor import BudgetMonitor
from mindroom.commands.handler import handle_command
from mindroom.commands.model_commands import handle_model_command, handle_structured_model_command
from mindroom.commands.parsing import command_parser
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing, ReasoningConfig
from mindroom.entity_resolution import entity_identity_registry
from mindroom.message_target import MessageTarget
from mindroom.model_selection import command_result_content_to_dict
from mindroom.thread_models import (
    _get_thread_model_override,
    _store_path,
    resolve_thread_model_override,
    set_thread_model_override,
)
from mindroom.turn_model import ModelScope, TeamTurnModelSelection, resolve_team_turn_models, resolve_turn_model
from mindroom.turn_record import TurnRecord
from tests.authorization_helpers import make_test_command_handler_context
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths
from tests.test_model_selection_scope import ROOM, USER, joined_response, picker_client, picker_setup, root_event
from tests.test_olm_to_device import olm_transport
from tests.test_turns_focused import _build_harness, _in_room

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths


_LEVELS = ReasoningConfig(levels=["low", "high"], default="low")


_ROOT_CHOICE = {
    "version": 1,
    "runtime_user_id": "@mindroom_helper:example.org",
    "runtime_device_id": "DEVICE",
    "model": "leveled@high",
}


def test_parse_thread_model_choice() -> None:
    """A valid root choice names one runtime and preserves the model reference exactly."""
    choice = model_selection.parse_thread_model_choice({"io.mindroom.thread_model": _ROOT_CHOICE})
    assert choice is not None
    assert (choice.runtime_user_id, choice.runtime_device_id, choice.model) == (
        "@mindroom_helper:example.org",
        "DEVICE",
        "leveled@high",
    )
    assert model_selection.parse_thread_model_choice({}) is None


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "leveled@high",
        {"version": 1, "model": "leveled@high"},
        {**_ROOT_CHOICE, "version": True},
        {**_ROOT_CHOICE, "version": 1.0},
        {**_ROOT_CHOICE, "version": 2},
        {"version": 1, "runtime_user_id": "@helper:example.org", "model": "leveled@high"},
        {**_ROOT_CHOICE, "runtime_device_id": "D" * 256},
        {**_ROOT_CHOICE, "runtime_device_id": " DEVICE "},
        {**_ROOT_CHOICE, "runtime_device_id": 1},
        {**_ROOT_CHOICE, "runtime_user_id": 1},
        {**_ROOT_CHOICE, "runtime_user_id": "a" * 1025},
        {**_ROOT_CHOICE, "model": ["leveled@high"]},
        {**_ROOT_CHOICE, "model": "a" * 1025},
        {**_ROOT_CHOICE, "model": " leveled@high "},
        {**_ROOT_CHOICE, "model": ""},
        {**_ROOT_CHOICE, "operation": "reset"},
    ],
)
def test_parse_thread_model_choice_ignores_invalid_metadata(raw: object) -> None:
    """Malformed metadata cannot become a model pick or reject a conversation turn."""
    assert model_selection.parse_thread_model_choice({"io.mindroom.thread_model": raw}) is None


def _helper_override(paths: RuntimePaths, config: Config) -> str | None:
    return resolve_thread_model_override(paths, "$root", config=config).active.get("helper")


@pytest.mark.asyncio
async def test_structured_model_command_still_refreshes_encryption_recipients(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unlike catalog discovery, a command replies in the room and must refresh the sending client's roster."""
    scope_client, config, paths, index, router, agent = picker_setup(tmp_path)
    joined = {router: {}, agent: {}, USER: {}}
    async with olm_transport(
        sender=router,
        durable_path=tmp_path / "crypto",
        on_request=lambda _: web.json_response({"joined": joined}),
    ) as (client, _, requests, _):
        session = client._durable_session
        assert session is not None
        client.rooms[ROOM] = nio.MatrixRoom(ROOM, router, encrypted=True)
        cache = session._outbound.member_cache
        cache[ROOM] = ["@former:example.org", router]
        monkeypatch.setattr(client, "room_get_event", scope_client.room_get_event)
        await handle_structured_model_command(
            {
                "io.mindroom.model_selection": {
                    "version": 1,
                    "runtime_user_id": router,
                    "runtime_device_id": client.device_id,
                    "operation": "set",
                    "model": "default",
                },
            },
            client=client,
            config=config,
            runtime_paths=paths,
            membership_index=index,
            room_id=ROOM,
            thread_id="$root",
            requester_user_id=USER,
            command_event_id="$command",
        )
        assert _helper_override(paths, config) == "default"
        assert set(cache[ROOM]) == set(joined)
        assert len(requests) == 2


@pytest.mark.parametrize(
    ("operation", "model", "expected"),
    [
        ("reset", None, None),
        ("set", "reset", "reset"),
        ("set", "list", "list"),
        ("set", "default", "default"),
        ("set", "leveled@high", "leveled@high"),
    ],
)
@pytest.mark.asyncio
async def test_explicit_model_operation(
    tmp_path: Path,
    operation: str,
    model: str | None,
    expected: str | None,
) -> None:
    """Explicit reset clears even with a reset key; explicit set never uses aliases."""
    client, config, paths, index, router, _ = picker_setup(tmp_path)
    config.models.update({name: ModelConfig(provider="openai", id="test-model") for name in ("reset", "list")})
    config.models["leveled"] = ModelConfig(provider="openai", id="test-model", reasoning=_LEVELS)
    set_thread_model_override(
        paths,
        thread_id="$root",
        model_name="default",
        entity_names=("helper",),
        config=config,
    )
    metadata = {"version": 1, "runtime_user_id": router, "runtime_device_id": "DEVICE", "operation": operation}
    if model is not None:
        metadata["model"] = model
    event = root_event(
        event_id="$command",
        content={"body": "!model reset", "msgtype": "m.text", "io.mindroom.model_selection": metadata},
    )
    command = command_parser.parse(event.body)
    results = []

    async def record(text: str, *, extra_content: dict | None = None) -> None:
        results.append((text, extra_content))

    context = make_test_command_handler_context(
        client=client,
        config=config,
        runtime_paths=paths,
        logger=MagicMock(),
        stable_target=MessageTarget.resolve(ROOM, "$root", "$command"),
        record_handled_turn=AsyncMock(),
        record_command_result=record,
        send_response=AsyncMock(return_value="$reply"),
        agent_reply_memberships=index,
    )
    await handle_command(context=context, room=client.rooms[ROOM], event=event, command=command, requester_user_id=USER)
    assert _helper_override(paths, config) == expected
    result = results[0][1]["io.mindroom.model_selection_result"]
    assert result["operation"] == operation
    assert result["status"] == "applied"
    assert result["override"] == expected


@pytest.mark.parametrize("failure", ["malformed", "missing_root", "unknown_model", "unknown_level", "padded_model"])
@pytest.mark.asyncio
async def test_structured_rejection_never_falls_back_to_body(tmp_path: Path, failure: str) -> None:
    """Rejected metadata or scope must leave the override untouched despite valid body."""
    client, config, paths, index, router, _ = picker_setup(tmp_path)
    config.models["reset"] = ModelConfig(provider="openai", id="test-model")
    set_thread_model_override(
        paths,
        thread_id="$root",
        model_name="default",
        entity_names=("helper",),
        config=config,
    )
    metadata = {"version": 1, "runtime_user_id": router, "runtime_device_id": "DEVICE", "operation": "reset"}
    if failure == "malformed":
        metadata["model"] = "reset"
    elif failure == "missing_root":
        client.room_get_event.return_value = nio.RoomGetEventError("Not found", "M_NOT_FOUND")
    elif failure == "unknown_model":
        metadata.update(operation="set", model="deleted")
    elif failure == "unknown_level":
        metadata.update(operation="set", model="reset@high")
    elif failure == "padded_model":
        # Model names cannot hold spaces, so a padded key names no model and is never trimmed to "reset".
        metadata.update(operation="set", model=" reset ")
    event = root_event(
        event_id="$command",
        content={"body": "!model reset", "msgtype": "m.text", "io.mindroom.model_selection": metadata},
    )
    command = command_parser.parse(event.body)
    results = []

    async def record(text: str, *, extra_content: dict | None = None) -> None:
        results.append((text, extra_content))

    context = make_test_command_handler_context(
        client=client,
        config=config,
        runtime_paths=paths,
        logger=MagicMock(),
        stable_target=MessageTarget.resolve(ROOM, "$root", "$command"),
        record_handled_turn=AsyncMock(),
        record_command_result=record,
        send_response=AsyncMock(return_value="$reply"),
        agent_reply_memberships=index,
    )
    await handle_command(context=context, room=client.rooms[ROOM], event=event, command=command, requester_user_id=USER)
    assert _helper_override(paths, config) == "default"
    assert "❌" in results[0][0]
    if failure == "malformed":
        assert results[0][1] is None
    else:
        result = results[0][1]["io.mindroom.model_selection_result"]
        assert result["status"] == "rejected"
        assert "override" not in result


@pytest.mark.parametrize(
    "reason",
    [
        "not_router",
        "room_unavailable",
        "not_joined",
        "scope_check_error",
        "thread_root_unavailable",
        "thread_root_unreadable",
        "not_thread_root",
        "no_addressable_agent",
        "churn_before_root",
        "churn_after_root",
    ],
)
@pytest.mark.parametrize("operation", ["set", "reset"])
@pytest.mark.asyncio
async def test_every_scope_denial_leaves_the_override_untouched(tmp_path: Path, reason: str, operation: str) -> None:
    """Any scope that is not a granted picker scope rejects the command without setting or clearing an override."""
    client, config, paths, index, router, _ = picker_setup(tmp_path)
    config.models["other"] = ModelConfig(provider="openai", id="other-model")
    set_thread_model_override(paths, thread_id="$root", model_name="default", entity_names=("helper",), config=config)
    metadata = {"version": 1, "runtime_user_id": router, "runtime_device_id": "DEVICE", "operation": operation}
    if operation == "set":
        metadata["model"] = "other"
    event = root_event(
        event_id="$command",
        content={"body": f"!model {operation}", "msgtype": "m.text", "io.mindroom.model_selection": metadata},
    )
    results = []

    async def record(text: str, *, extra_content: dict | None = None) -> None:
        results.append((text, extra_content))

    context = make_test_command_handler_context(
        client=client,
        config=config,
        runtime_paths=paths,
        logger=MagicMock(),
        stable_target=MessageTarget.resolve(ROOM, "$root", "$command"),
        record_handled_turn=AsyncMock(),
        record_command_result=record,
        send_response=AsyncMock(return_value="$reply"),
        agent_reply_memberships=index,
    )
    root_reads = {"churn_before_root": 0, "churn_after_root": 1}.get(reason)
    if root_reads is None:
        scope_context = patch(
            "mindroom.commands.model_commands.validate_model_picker_scope",
            new=AsyncMock(return_value=reason),
        )
    else:
        client.joined_members.side_effect = [
            *([client.joined_members.return_value] * root_reads),
            *(nio.RoomRecipientsChangedError("room membership changed during lookup") for _ in range(4)),
        ]
        scope_context = nullcontext()
    with scope_context:
        await handle_command(
            context=context,
            room=client.rooms[ROOM],
            event=event,
            command=command_parser.parse(event.body),
            requester_user_id=USER,
        )
    assert _helper_override(paths, config) == "default"
    result = results[0][1]["io.mindroom.model_selection_result"]
    assert result["status"] == "rejected"
    assert "override" not in result
    if root_reads is not None:
        assert client.room_get_event.await_count == root_reads
        assert client.joined_members.await_count == root_reads + 4


@pytest.mark.parametrize("wrong_target", ["runtime_user_id", "runtime_device_id"])
@pytest.mark.asyncio
async def test_other_runtime_target_never_owns_checkpoint(tmp_path: Path, wrong_target: str) -> None:
    """A second runtime device must not admit or acknowledge the selected device's command."""
    client, config, paths, _, router, _ = picker_setup(tmp_path)
    harness = _build_harness(config, tmp_path / "turns", agent_name="router")
    executor = harness.dispatcher.deps.command_executor
    executor.deps.runtime.client = client
    metadata = {
        "version": 1,
        "runtime_user_id": router,
        "runtime_device_id": "DEVICE",
        "operation": "set",
        "model": "default",
    }
    metadata[wrong_target] = "@other:localhost" if wrong_target == "runtime_user_id" else "SECOND_DEVICE"
    event = root_event(
        event_id="$command",
        content={"body": "!model default", "msgtype": "m.text", "io.mindroom.model_selection": metadata},
    )
    command = command_parser.parse(event.body)
    owned = await executor.execute_if_owned(
        client.rooms[ROOM],
        event,
        USER,
        command,
        dispatch=MagicMock(target=MessageTarget.resolve(ROOM, "$root", "$command")),
        handled_turn=TurnRecord.create(["$command"]),
        acts_for_requester=False,
        contact_owner_substituted=False,
        has_turn_restrictions=False,
    )
    assert owned is False
    assert await harness.turn_store.get_turn_record("$command") is None
    assert not harness.gateway.sent
    assert _helper_override(paths, config) is None


@pytest.mark.asyncio
async def test_structured_selection_runs_on_the_runtime_it_names(tmp_path: Path) -> None:
    """The device that answered discovery runs the selection that names it, though it answers no other command."""
    client, config, _, _, router, _ = picker_setup(tmp_path)
    executor = _build_harness(config, tmp_path / "turns", agent_name="router").dispatcher.deps.command_executor
    executor.deps.runtime.client = client
    metadata = {"version": 1, "runtime_user_id": router, "runtime_device_id": "DEVICE", "operation": "reset"}
    event = root_event(
        event_id="$command",
        content={"body": "!model reset", "msgtype": "m.text", "io.mindroom.model_selection": metadata},
    )
    with patch.object(executor, "execute", new=AsyncMock()) as execute:
        owned = await executor.execute_if_owned(
            client.rooms[ROOM],
            event,
            USER,
            command_parser.parse(event.body),
            dispatch=MagicMock(
                target=MessageTarget.resolve(ROOM, "$root", "$command"),
                requester_user_id=USER,
                context=MagicMock(all_mentioned_agents=[], planning_thread_history=[]),
            ),
            handled_turn=TurnRecord.create(["$command"]),
            acts_for_requester=False,
            contact_owner_substituted=False,
            has_turn_restrictions=False,
        )
    assert owned is True
    execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_command_is_aimed_by_its_requester_mentions_and_thread(tmp_path: Path) -> None:
    """Whom a command is aimed at is decided from the dispatch's requester, mentioned agents and thread history."""
    client, config, _, _, _, _ = picker_setup(tmp_path)
    executor = _build_harness(config, tmp_path / "turns", agent_name="router").dispatcher.deps.command_executor
    executor.deps.runtime.client = client
    event = root_event(event_id="$command", content={"body": "!help", "msgtype": "m.text"})
    command = command_parser.parse(event.body)
    mentioned, history = [MagicMock()], [MagicMock()]
    aims = AsyncMock(return_value=False)
    with patch("mindroom.turn_policy.TurnPolicy.aims_command_at_me", new=aims):
        owned = await executor.execute_if_owned(
            client.rooms[ROOM],
            event,
            USER,
            command,
            dispatch=MagicMock(
                target=MessageTarget.resolve(ROOM, "$root", "$command"),
                requester_user_id=USER,
                context=MagicMock(all_mentioned_agents=mentioned, planning_thread_history=history),
            ),
            handled_turn=TurnRecord.create(["$command"]),
            acts_for_requester=False,
            contact_owner_substituted=False,
            has_turn_restrictions=False,
        )
    assert owned is False
    aims.assert_awaited_once_with(
        client.rooms[ROOM],
        USER,
        command,
        mentioned,
        history,
        source_event_id="$command",
        names_me=False,
    )


@pytest.mark.asyncio
async def test_replay_preserves_result_after_single_real_mutation(tmp_path: Path) -> None:
    """A failed Matrix send must replay the frozen result even after current state changes."""
    client, config, paths, _, router, _ = picker_setup(tmp_path)
    harness = _build_harness(config, tmp_path / "turns", agent_name="router")
    executor = harness.dispatcher.deps.command_executor
    executor.deps.runtime.client = client
    metadata = {
        "version": 1,
        "runtime_user_id": router,
        "runtime_device_id": "DEVICE",
        "operation": "set",
        "model": "default",
    }
    event = root_event(
        event_id="$command",
        content={"body": "!model default", "msgtype": "m.text", "io.mindroom.model_selection": metadata},
    )
    command = command_parser.parse(event.body)
    target = MessageTarget.resolve(ROOM, "$root", "$command")
    sent = []

    async def fail_send(request: object) -> None:
        sent.append(request)

    with patch.object(harness.gateway, "send_text", new=fail_send), pytest.raises(RuntimeError, match="did not return"):
        await executor.execute(
            client.rooms[ROOM],
            event,
            USER,
            command,
            target=target,
            handled_turn=TurnRecord.create(["$command"]),
            acts_for_requester=False,
        )
    pending = await harness.turn_store.get_turn_record("$command")
    assert pending is not None
    assert _helper_override(paths, config) == "default"
    saved = json.dumps(command_result_content_to_dict(pending.command_result_extra_content), sort_keys=True)
    assert sent[0].extra_content["io.mindroom.model_selection_result"]["command_event_id"] == "$command"
    # A different writer changes the live state after the failed send. Replay
    # must preserve the first outcome without reapplying its old mutation.
    config.models["later"] = ModelConfig(provider="openai", id="later-model")
    set_thread_model_override(
        paths,
        thread_id="$root",
        model_name="later",
        entity_names=("helper",),
        config=config,
    )
    await executor.execute(
        client.rooms[ROOM],
        event,
        USER,
        command,
        target=target,
        handled_turn=pending,
        acts_for_requester=False,
    )
    assert _helper_override(paths, config) == "later"
    assert json.dumps(harness.gateway.sent[0].extra_content, sort_keys=True) == saved
    assert harness.gateway.sent[0].response_text == sent[0].response_text
    assert harness.gateway.sent[0].delivery_turn_id == sent[0].delivery_turn_id


@pytest.mark.asyncio
async def test_crash_before_result_returns_uncertainty_without_success(tmp_path: Path) -> None:
    """An execution-start checkpoint cannot manufacture applied metadata after restart."""
    client, config, _, _, router, _ = picker_setup(tmp_path)
    harness = _build_harness(config, tmp_path / "turns", agent_name="router")
    executor = harness.dispatcher.deps.command_executor
    executor.deps.runtime.client = client
    event = root_event(
        event_id="$command",
        content={
            "body": "!model default",
            "msgtype": "m.text",
            "io.mindroom.model_selection": {
                "version": 1,
                "runtime_user_id": router,
                "runtime_device_id": "DEVICE",
                "operation": "set",
                "model": "default",
            },
        },
    )
    command = command_parser.parse(event.body)
    pending = await harness.turn_store.record_pending_turn(
        _in_room(TurnRecord.create(["$command"], completed=False, command_execution_started=True), ROOM),
    )
    assert pending is not None
    await executor.execute(
        client.rooms[ROOM],
        event,
        USER,
        command,
        target=MessageTarget.resolve(ROOM, "$root", "$command"),
        handled_turn=pending.record,
        acts_for_requester=False,
    )
    assert "uncertain" in harness.gateway.sent[0].response_text
    assert harness.gateway.sent[0].extra_content is None


@pytest.mark.parametrize("second_structured", [False, True])
@pytest.mark.asyncio
async def test_same_thread_senders_cannot_overtake_waiting_model_command(
    tmp_path: Path,
    *,
    second_structured: bool,
) -> None:
    """A second sender's text or picker command must wait behind pending scope proof."""
    client, config, paths, _, router, agent = picker_setup(tmp_path)
    config.models["later"] = ModelConfig(provider="openai", id="later-model")
    second_user = "@second:localhost"
    config.agents["helper"].access.users.append(second_user)
    client.joined_members.return_value = joined_response(USER, second_user, router, agent)
    harness = _build_harness(config, tmp_path / "turns", agent_name="router")
    executor = harness.dispatcher.deps.command_executor
    executor.deps.runtime.client = client
    first_read = asyncio.Event()
    release_first = asyncio.Event()
    reads = 0

    async def read_root(*_args: object) -> nio.RoomGetEventResponse:
        nonlocal reads
        reads += 1
        if reads == 1:
            first_read.set()
            await release_first.wait()
        return nio.RoomGetEventResponse.from_dict(root_event().source)

    client.room_get_event.side_effect = read_root

    def event_for(event_id: str, sender: str, model: str, *, structured: bool) -> nio.Event:
        content = {"body": f"!model {model}", "msgtype": "m.text"}
        if structured:
            content["io.mindroom.model_selection"] = {
                "version": 1,
                "runtime_user_id": router,
                "runtime_device_id": "DEVICE",
                "operation": "set",
                "model": model,
            }
        return root_event(event_id=event_id, sender=sender, content=content)

    async def run(event: nio.RoomMessageText) -> None:
        command = command_parser.parse(event.body)
        await executor.execute(
            client.rooms[ROOM],
            event,
            event.sender,
            command,
            target=MessageTarget.resolve(ROOM, "$root", event.event_id),
            handled_turn=TurnRecord.create([event.event_id]),
            acts_for_requester=False,
        )

    first = asyncio.create_task(run(event_for("$first", USER, "default", structured=True)))
    await first_read.wait()
    second = asyncio.create_task(run(event_for("$second", second_user, "later", structured=second_structured)))
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(second), timeout=0.2)
        assert _helper_override(paths, config) is None
    finally:
        release_first.set()
        await asyncio.gather(first, second)
    assert _helper_override(paths, config) == "later"
    assert [request.delivery_turn_id for request in harness.gateway.sent] == ["$first", "$second"]


OTHER = "@other:localhost"


def restricted_config(tmp_path: Path) -> Config:
    """Return ``helper`` addressable by USER and OTHER, and ``restricted`` addressable only by OTHER."""
    return bind_runtime_paths(
        Config(
            agents={
                "helper": AgentConfig(display_name="Helper", access=ResponderAccessConfig(users=[USER, OTHER])),
                "restricted": AgentConfig(display_name="Restricted", access=ResponderAccessConfig(users=[OTHER])),
            },
            models={
                "default": ModelConfig(provider="openai", id="test-model"),
                "cheap": ModelConfig(provider="openai", id="cheap-model"),
                "expensive": ModelConfig(provider="openai", id="expensive-model"),
            },
        ),
        test_runtime_paths(tmp_path),
    )


def resolved_thread_models(config: Config, paths: RuntimePaths) -> dict[str, str]:
    """Return the model each agent of ``restricted_config`` runs with in the ``$root`` thread."""
    return {
        name: resolve_turn_model(
            config,
            paths,
            ModelScope(entity=name, room_id=ROOM, thread_id="$root"),
            None,
        ).model_name
        for name in ("helper", "restricted")
    }


def _run_model_command(
    config: Config,
    args_text: str,
    requester_user_id: str,
    *,
    joined_names: tuple[str, ...] | None = None,
) -> str:
    paths = runtime_paths_for(config)
    registry = entity_identity_registry(config, paths)
    names = (*config.agents, *config.teams) if joined_names is None else joined_names
    client = picker_client(config, paths, requester_user_id, *(registry.current_id(name).full_id for name in names))
    text, _ = handle_model_command(
        args_text,
        client=client,
        config=config,
        runtime_paths=paths,
        membership_index=AgentReplyMembershipIndex(),
        room_id=ROOM,
        thread_id="$root",
        requester_user_id=requester_user_id,
        command_event_id="$command",
    )
    return text


def test_thread_overrides_keep_the_selection_of_entities_the_next_setter_cannot_address(tmp_path: Path) -> None:
    """Each setter changes or resets only the entities it may address, so a restricted entity keeps its selection."""
    config = restricted_config(tmp_path)
    paths = runtime_paths_for(config)

    for args_text, requester_user_id, expected in (
        ("expensive", OTHER, {"helper": "expensive", "restricted": "expensive"}),
        ("cheap", USER, {"helper": "cheap", "restricted": "expensive"}),
        ("reset", USER, {"helper": "default", "restricted": "expensive"}),
        ("reset", OTHER, {"helper": "default", "restricted": "default"}),
    ):
        _run_model_command(config, args_text, requester_user_id)
        assert resolved_thread_models(config, paths) == expected, (args_text, requester_user_id)


def test_team_thread_override_governs_members_a_team_only_requester_reaches(tmp_path: Path) -> None:
    """A requester whom only the team admits switches the model of the team's members during its turns too."""
    config = bind_runtime_paths(
        Config(
            agents={"code": AgentConfig(display_name="Code", access=ResponderAccessConfig(users=[OTHER]))},
            teams={
                "squad": TeamConfig(
                    display_name="Squad",
                    role="Ship code",
                    agents=["code"],
                    access=ResponderAccessConfig(users=[USER]),
                ),
            },
            models={
                "default": ModelConfig(provider="openai", id="test-model"),
                "expensive": ModelConfig(provider="openai", id="expensive-model"),
            },
        ),
        test_runtime_paths(tmp_path),
    )

    _run_model_command(config, "expensive", USER)

    assert resolve_team_turn_models(
        config,
        runtime_paths_for(config),
        ModelScope(entity="squad", room_id=ROOM, thread_id="$root"),
        ["code"],
        None,
    ) == TeamTurnModelSelection(team_model_name="expensive", member_model_names={"code": "expensive"})


@pytest.mark.asyncio
async def test_structured_picker_keeps_the_selection_of_entities_the_requester_cannot_address(tmp_path: Path) -> None:
    """A picker set or reset changes only the entities its requester may address."""
    config = restricted_config(tmp_path)
    paths = runtime_paths_for(config)
    registry = entity_identity_registry(config, paths)
    agents = (registry.current_id(name).full_id for name in ("helper", "restricted"))
    client = picker_client(config, paths, USER, OTHER, *agents)
    context = make_test_command_handler_context(
        client=client,
        config=config,
        runtime_paths=paths,
        logger=MagicMock(),
        stable_target=MessageTarget.resolve(ROOM, "$root", "$command"),
        record_handled_turn=AsyncMock(),
        record_command_result=AsyncMock(),
        send_response=AsyncMock(return_value="$reply"),
        agent_reply_memberships=AgentReplyMembershipIndex(),
    )

    for number, (requester_user_id, operation, model, expected) in enumerate(
        (
            (OTHER, "set", "expensive", {"helper": "expensive", "restricted": "expensive"}),
            (USER, "set", "cheap", {"helper": "cheap", "restricted": "expensive"}),
            (USER, "reset", None, {"helper": "default", "restricted": "expensive"}),
        ),
    ):
        metadata = {
            "version": 1,
            "runtime_user_id": client.user_id,
            "runtime_device_id": "DEVICE",
            "operation": operation,
        }
        if model is not None:
            metadata["model"] = model
        event = root_event(
            event_id=f"$command{number}",
            sender=requester_user_id,
            content={"body": "!model", "msgtype": "m.text", "io.mindroom.model_selection": metadata},
        )
        await handle_command(
            context=context,
            room=client.rooms[ROOM],
            event=event,
            command=command_parser.parse(event.body),
            requester_user_id=requester_user_id,
        )
        assert resolved_thread_models(config, paths) == expected, (requester_user_id, operation)


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [False, True], ids=["typed", "picker"])
async def test_model_reset_clears_overrides_for_a_responder_that_left(tmp_path: Path, *, structured: bool) -> None:
    """Reset must not leave a choice that takes effect when the absent responder rejoins."""
    config = restricted_config(tmp_path)
    paths = runtime_paths_for(config)
    registry = entity_identity_registry(config, paths)
    helper, restricted = (registry.current_id(name).full_id for name in ("helper", "restricted"))
    client = picker_client(config, paths, OTHER, helper, restricted)
    index = AgentReplyMembershipIndex()

    def typed(args: str, requester: str = OTHER) -> str:
        text, _ = handle_model_command(
            args,
            client=client,
            config=config,
            runtime_paths=paths,
            membership_index=index,
            room_id=ROOM,
            thread_id="$root",
            requester_user_id=requester,
            command_event_id="$command",
        )
        return text

    assert typed("expensive").startswith("✅")
    assert resolved_thread_models(config, paths) == {"helper": "expensive", "restricted": "expensive"}
    room = client.rooms[ROOM]
    room.remove_member(restricted)
    client.joined_members.return_value = joined_response(client.user_id, OTHER, helper)

    if structured:
        text, result = await handle_structured_model_command(
            {
                "io.mindroom.model_selection": {
                    "version": 1,
                    "runtime_user_id": client.user_id,
                    "runtime_device_id": "DEVICE",
                    "operation": "reset",
                },
            },
            client=client,
            config=config,
            runtime_paths=paths,
            membership_index=index,
            room_id=ROOM,
            thread_id="$root",
            requester_user_id=OTHER,
            command_event_id="$reset",
        )
        assert result is not None
        assert result["io.mindroom.model_selection_result"]["status"] == "applied"
    else:
        assert typed("reset", "@outsider:localhost") == "❌ This thread is unavailable for model selection."
        assert resolved_thread_models(config, paths) == {"helper": "expensive", "restricted": "expensive"}
        text = typed("reset")
    assert text.startswith("✅")

    room.add_member(restricted, None, None)
    assert resolved_thread_models(config, paths) == {"helper": "default", "restricted": "default"}


def test_model_show_does_not_expose_other_responders_overrides(tmp_path: Path) -> None:
    """Showing the thread's overrides must not claim one for an entity it does not apply to."""
    config = restricted_config(tmp_path)
    _run_model_command(config, "expensive", OTHER)
    _run_model_command(config, "cheap", USER)

    shown = _run_model_command(config, "", USER)

    assert "This thread has a shared override: `cheap`." in shown
    assert "restricted" not in shown


def test_model_command_sets_a_model_at_a_level_and_lists_the_levels(tmp_path: Path) -> None:
    """``!model name@level`` stores the reference; an unsupported level names the levels the model supports."""
    config = restricted_config(tmp_path)
    config.models["cheap"] = ModelConfig(provider="openai", id="cheap-model", reasoning=_LEVELS)
    paths = runtime_paths_for(config)

    assert "`cheap@high`" in _run_model_command(config, "cheap@high", USER)
    assert resolved_thread_models(config, paths)["helper"] == "cheap@high"
    rejected = _run_model_command(config, "cheap@xhigh", USER)
    assert rejected.startswith("❌ unsupported level 'xhigh' for cheap; supported: low, high.")
    assert "Available models:" not in rejected
    assert resolved_thread_models(config, paths)["helper"] == "cheap@high"


@pytest.mark.asyncio
async def test_thread_override_leaves_entities_the_requester_cannot_address(tmp_path: Path) -> None:
    """A member excluded by an agent's access cannot switch the model that agent uses in the thread."""
    config = restricted_config(tmp_path)
    paths = runtime_paths_for(config)
    registry = entity_identity_registry(config, paths)
    client = picker_client(config, paths, USER, *(registry.current_id(name).full_id for name in config.agents))
    room = client.rooms[ROOM]
    event = root_event(event_id="$command", content={"body": "!model expensive", "msgtype": "m.text"})
    context = make_test_command_handler_context(
        client=client,
        config=config,
        runtime_paths=paths,
        logger=MagicMock(),
        stable_target=MessageTarget.resolve(ROOM, "$root", "$command"),
        record_handled_turn=AsyncMock(),
        record_command_result=AsyncMock(),
        send_response=AsyncMock(return_value="$reply"),
        agent_reply_memberships=AgentReplyMembershipIndex(),
    )

    await handle_command(
        context=context,
        room=room,
        event=event,
        command=command_parser.parse(event.body),
        requester_user_id=USER,
    )

    assert resolved_thread_models(config, paths) == {"helper": "expensive", "restricted": "default"}


async def _model_command_reply(
    tmp_path: Path,
    body: str,
    *,
    thread_model: str | None = None,
    picker_operation: str | None = None,
    unavailable_store: bool = False,
) -> tuple[str, dict | None]:
    """Run USER's command through the handler and return its reply and the content recorded beside it.

    The command is typed unless `picker_operation` makes it the picker's structured one.
    """
    client, config, paths, index, router, _ = picker_setup(tmp_path)
    config.models["leveled"] = ModelConfig(provider="openai", id="other-model", reasoning=_LEVELS)
    if thread_model is not None:
        set_thread_model_override(
            paths,
            thread_id="$root",
            model_name=thread_model,
            entity_names=("helper",),
            config=config,
        )
    if unavailable_store:
        store = _store_path(paths)
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text("not json", encoding="utf-8")
    content: dict[str, object] = {"body": body, "msgtype": "m.text"}
    if picker_operation is not None:
        content["io.mindroom.model_selection"] = {
            "version": 1,
            "runtime_user_id": router,
            "runtime_device_id": "DEVICE",
            "operation": picker_operation,
        }
    event = root_event(event_id="$command", content=content)
    results = []

    async def record(text: str, *, extra_content: dict | None = None) -> None:
        results.append((text, extra_content))

    context = make_test_command_handler_context(
        client=client,
        config=config,
        runtime_paths=paths,
        logger=MagicMock(),
        stable_target=MessageTarget.resolve(ROOM, "$root", "$command"),
        record_handled_turn=AsyncMock(),
        record_command_result=record,
        send_response=AsyncMock(return_value="$reply"),
        agent_reply_memberships=index,
    )
    await handle_command(
        context=context,
        room=client.rooms[ROOM],
        event=event,
        command=command_parser.parse(event.body),
        requester_user_id=USER,
    )
    resets = body.endswith(("reset", "clear"))
    assert _helper_override(paths, config) == (None if resets else thread_model or "leveled@high")
    if resets and not unavailable_store and thread_model is None:
        record = _get_thread_model_override(paths, "$root")
        assert record is not None
        assert record["opening_model_consumed"] == "1"
    return results[0]


@pytest.mark.parametrize(
    ("body", "thread_model", "operation"),
    [
        ("!model leveled@high", None, {"operation": "set", "model": "leveled@high", "override": "leveled@high"}),
        ("/model reset", "leveled", {"operation": "reset", "override": None}),
    ],
)
@pytest.mark.asyncio
async def test_typed_model_command_is_acknowledged_like_the_pickers(
    tmp_path: Path,
    body: str,
    thread_model: str | None,
    operation: dict[str, object],
) -> None:
    """A typed set or reset carries the picker's result, tied to its command event, so a client can pair the two."""
    config = picker_setup(tmp_path)[1]
    router = entity_identity_registry(config, runtime_paths_for(config)).current_id("router").full_id

    text, result = await _model_command_reply(tmp_path, body, thread_model=thread_model)
    assert text.startswith("✅")
    assert result == {
        "io.mindroom.model_selection_result": {
            "version": 1,
            "command_event_id": "$command",
            "room_id": ROOM,
            "thread_id": "$root",
            "runtime_user_id": router,
            "runtime_device_id": "DEVICE",
            "status": "applied",
            **operation,
        },
    }


@pytest.mark.parametrize("body", ["!model", "!model list", "!model missing", "!model leveled@xhigh"])
@pytest.mark.asyncio
async def test_typed_model_command_that_selects_nothing_carries_no_result(tmp_path: Path, body: str) -> None:
    """A listing or a refusal stays an ordinary reply: nothing marks it as a selection."""
    text, result = await _model_command_reply(tmp_path, body, thread_model="leveled")
    assert result is None
    if body not in {"!model", "!model list"}:
        assert "Available models:" not in text


@pytest.mark.parametrize("body", ["!model reset", "/model clear"])
@pytest.mark.asyncio
async def test_typed_reset_with_no_override_to_remove_carries_no_result(tmp_path: Path, body: str) -> None:
    """A typed reset that removed nothing says so in an ordinary reply: an applied result would claim a reset."""
    assert await _model_command_reply(tmp_path, body) == (
        "This thread has no model override for the agents and teams you may address.",
        None,
    )


@pytest.mark.asyncio
async def test_picker_reset_with_no_override_to_remove_is_still_acknowledged(tmp_path: Path) -> None:
    """The picker's result acknowledges its operation, so its client stops waiting whether or not anything changed."""
    config = picker_setup(tmp_path)[1]
    router = entity_identity_registry(config, runtime_paths_for(config)).current_id("router").full_id

    text, result = await _model_command_reply(tmp_path, "!model reset", picker_operation="reset")

    assert text == "This thread has no model override for the agents and teams you may address."
    assert result == {
        "io.mindroom.model_selection_result": {
            "version": 1,
            "command_event_id": "$command",
            "room_id": ROOM,
            "thread_id": "$root",
            "runtime_user_id": router,
            "runtime_device_id": "DEVICE",
            "operation": "reset",
            "status": "applied",
            "override": None,
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("picker_operation", [None, "reset"], ids=["typed", "picker"])
async def test_failed_model_reset_reports_unavailable_storage(tmp_path: Path, picker_operation: str | None) -> None:
    """Failing to read the store is not a successful empty reset."""
    text, extra = await _model_command_reply(
        tmp_path,
        "!model reset",
        picker_operation=picker_operation,
        unavailable_store=True,
    )
    assert "storage is unavailable" in text
    if picker_operation is None:
        assert extra is None
    else:
        assert extra is not None
        result = extra["io.mindroom.model_selection_result"]
        assert result["status"] == "rejected"
        assert "storage is unavailable" in result["error"]


@pytest.mark.parametrize("args_text", ["default", "reset"])
def test_typed_model_command_outside_a_thread_carries_no_result(tmp_path: Path, args_text: str) -> None:
    """A command refused for want of a thread selected nothing."""
    client, config, paths, index, _, _ = picker_setup(tmp_path)
    text, result = handle_model_command(
        args_text,
        client=client,
        config=config,
        runtime_paths=paths,
        membership_index=index,
        room_id=ROOM,
        thread_id=None,
        requester_user_id=USER,
        command_event_id="$command",
    )
    assert text.startswith("❌")
    assert result is None


@pytest.mark.parametrize("supply_room", [True, False], ids=["supplied-room", "no-room"])
def test_typed_model_command_without_cached_room(tmp_path: Path, *, supply_room: bool) -> None:
    """Use the room supplied by dispatch, but never pick a model without a joined roster."""
    client, config, paths, index, _, _ = picker_setup(tmp_path)
    room = client.rooms.pop(ROOM)

    text, _ = handle_model_command(
        "default",
        client=client,
        config=config,
        runtime_paths=paths,
        membership_index=index,
        room_id=ROOM,
        room=room if supply_room else None,
        thread_id="$root",
        requester_user_id=USER,
        command_event_id="$command",
    )

    if supply_room:
        assert text.startswith("✅")
        assert _helper_override(paths, config) == "default"
    else:
        assert text == "❌ This thread is unavailable for model selection."
        assert _helper_override(paths, config) is None


@pytest.mark.parametrize("structured", [False, True], ids=["typed", "picker"])
@pytest.mark.asyncio
async def test_model_command_reply_names_only_the_model_the_command_named(
    tmp_path: Path,
    *,
    structured: bool,
) -> None:
    """The reply is readable by the whole room, so it names only the model the command itself named.

    The model an agent inherits reaches only a requester who may address that agent, over to-device discovery;
    neither a set nor a reset may put its key, label, or provider ID into the room.
    """
    config = bind_runtime_paths(
        Config(
            agents={
                "private": AgentConfig(
                    display_name="Private",
                    model="hidden",
                    access=ResponderAccessConfig(users=[OTHER]),
                ),
            },
            models={
                "default": ModelConfig(provider="openai", id="test-model"),
                "hidden": ModelConfig(provider="openai", id="concealed-model-id", display_name="Concealed label"),
                "cheap": ModelConfig(provider="openai", id="cheap-model", display_name="Thrifty"),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    paths = runtime_paths_for(config)
    client = picker_client(config, paths, OTHER, entity_identity_registry(config, paths).current_id("private").full_id)
    replies = []

    async def record(text: str, *, extra_content: dict | None = None) -> None:
        replies.append((text, extra_content))

    context = make_test_command_handler_context(
        client=client,
        config=config,
        runtime_paths=paths,
        logger=MagicMock(),
        stable_target=MessageTarget.resolve(ROOM, "$root", "$command"),
        record_handled_turn=AsyncMock(),
        record_command_result=record,
        send_response=AsyncMock(return_value="$reply"),
        agent_reply_memberships=AgentReplyMembershipIndex(),
    )
    private_model = ModelScope(entity="private", room_id=ROOM, thread_id="$root")
    for operation, model in (("set", "cheap"), ("reset", None)):
        content: dict[str, object] = {"body": f"!model {model or 'reset'}", "msgtype": "m.text"}
        if structured:
            content["io.mindroom.model_selection"] = {
                "version": 1,
                "runtime_user_id": client.user_id,
                "runtime_device_id": "DEVICE",
                "operation": operation,
                **({"model": model} if model else {}),
            }
        event = root_event(event_id=f"$command-{operation}", sender=OTHER, content=content)
        await handle_command(
            context=context,
            room=client.rooms[ROOM],
            event=event,
            command=command_parser.parse(event.body),
            requester_user_id=OTHER,
        )
        assert resolve_turn_model(config, paths, private_model, None).model_name == (model or "hidden")

    assert [reply[1]["io.mindroom.model_selection_result"]["status"] for reply in replies] == ["applied", "applied"]
    sent = json.dumps(replies)
    assert not [secret for secret in ("hidden", "Concealed label", "concealed-model-id") if secret in sent]


def fenced_config(tmp_path: Path) -> Config:
    """Return ``coder`` fenced to local models and ``planner`` fenced to cloud models, both addressable by USER."""
    return bind_runtime_paths(
        Config(
            agents={
                "coder": AgentConfig(
                    display_name="Coder",
                    access=ResponderAccessConfig(users=[USER]),
                    model="local",
                    allowed_models=["local"],
                ),
                "planner": AgentConfig(
                    display_name="Planner",
                    access=ResponderAccessConfig(users=[USER]),
                    model="cloud",
                    allowed_models=["cloud"],
                ),
            },
            models={
                "default": ModelConfig(provider="openai", id="test-model"),
                "local": ModelConfig(provider="ollama", id="local-model"),
                "cloud": ModelConfig(provider="openai", id="cloud-model"),
            },
        ),
        test_runtime_paths(tmp_path),
    )


def test_thread_override_outside_every_addressable_fence_is_refused(tmp_path: Path) -> None:
    """One override covers every addressable entity, so a model one fence refuses is refused for the thread."""
    config = fenced_config(tmp_path)
    paths = runtime_paths_for(config)
    text = _run_model_command(config, "cloud", USER)
    assert text == "❌ `cloud` is not allowed here."
    assert "No models are available here." in _run_model_command(config, "list", USER)
    # Nothing was persisted, so the thread keeps inheriting each entity's own model.
    assert _get_thread_model_override(paths, "$root") is None


def test_thread_override_allowed_for_every_addressable_entity_is_applied(tmp_path: Path) -> None:
    """A model both fences allow still switches the whole thread."""
    config = bind_runtime_paths(
        Config(
            agents={
                "coder": AgentConfig(
                    display_name="Coder",
                    access=ResponderAccessConfig(users=[USER]),
                    model="local",
                    allowed_models=["local", "shared"],
                ),
                "planner": AgentConfig(
                    display_name="Planner",
                    access=ResponderAccessConfig(users=[USER]),
                    model="shared",
                    allowed_models=["local", "shared"],
                ),
            },
            models={
                "default": ModelConfig(provider="openai", id="test-model"),
                "local": ModelConfig(provider="ollama", id="local-model"),
                "shared": ModelConfig(provider="openai", id="shared-model"),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    paths = runtime_paths_for(config)
    assert _run_model_command(config, "shared", USER).startswith("✅")
    assert resolve_thread_model_override(paths, "$root", config=config).active == {
        "coder": "shared",
        "planner": "shared",
    }


@pytest.mark.asyncio
async def test_typed_and_structured_commands_share_the_joined_fence(tmp_path: Path) -> None:
    """An unjoined agent must not block a pick, and a joined denial reveals only the submitted alias."""
    config = fenced_config(tmp_path)
    paths = runtime_paths_for(config)
    registry = entity_identity_registry(config, paths)
    coder, planner = (registry.current_id(name).full_id for name in ("coder", "planner"))
    client = picker_client(config, paths, USER, coder)
    config.agents["planner"].rooms = []
    assert _run_model_command(config, "local", USER, joined_names=("coder",)).startswith("✅")
    assert resolve_thread_model_override(paths, "$root", config=config).active == {"coder": "local"}

    async def select(model: str) -> tuple[str, dict | None]:
        return await handle_structured_model_command(
            {
                "io.mindroom.model_selection": {
                    "version": 1,
                    "runtime_user_id": client.user_id,
                    "runtime_device_id": "DEVICE",
                    "operation": "set",
                    "model": model,
                },
            },
            client=client,
            config=config,
            runtime_paths=paths,
            membership_index=AgentReplyMembershipIndex(),
            room_id=ROOM,
            thread_id="$root",
            requester_user_id=USER,
            command_event_id="$command",
        )

    accepted, _ = await select("local")
    assert accepted.startswith("✅")
    client = picker_client(config, paths, USER, coder, planner)
    denied, result = await select("local")
    assert denied == "❌ `local` is not allowed here."
    assert result is not None
    assert result["io.mindroom.model_selection_result"]["error"] == "`local` is not allowed here."
    assert _run_model_command(config, "local", USER) == denied


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [False, True])
async def test_model_command_checks_live_requester_cap_before_changing_override(
    tmp_path: Path,
    structured: bool,
) -> None:
    """The priced alias fits the only joined fence but the requester's budget fallback does not."""
    config = fenced_config(tmp_path)
    paths = runtime_paths_for(config)
    config.agents["coder"].allowed_models = ["local", "default"]
    config.models["default"].pricing = ModelPricing(input=1, output=1)
    config.budgets = BudgetsConfig(fallback_model="cloud", monthly_limit_usd=100)
    budget = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    budget.caps.set(USER, 0, updated_by=USER, now=datetime.now(UTC))
    coder = entity_identity_registry(config, paths).current_id("coder").full_id
    client = picker_client(config, paths, USER, coder)
    set_thread_model_override(paths, thread_id="$root", model_name="local", entity_names=("coder",), config=config)

    class CommandArgs(TypedDict):
        client: nio.AsyncClient
        config: Config
        runtime_paths: RuntimePaths
        membership_index: AgentReplyMembershipIndex
        room_id: str
        thread_id: str
        requester_user_id: str
        command_event_id: str
        budget_monitor: BudgetMonitor

    kwargs: CommandArgs = {
        "client": client,
        "config": config,
        "runtime_paths": paths,
        "membership_index": AgentReplyMembershipIndex(),
        "room_id": ROOM,
        "thread_id": "$root",
        "requester_user_id": USER,
        "command_event_id": "$command",
        "budget_monitor": budget,
    }
    if structured:
        text, _ = await handle_structured_model_command(
            {
                "io.mindroom.model_selection": {
                    "version": 1,
                    "runtime_user_id": client.user_id,
                    "runtime_device_id": "DEVICE",
                    "operation": "set",
                    "model": "default",
                },
            },
            **kwargs,
        )
    else:
        text, _ = handle_model_command("default", **kwargs)
    assert text == "❌ `cloud` is not allowed here."
    assert resolve_thread_model_override(paths, "$root", config=config).active == {"coder": "local"}


def test_model_show_does_not_claim_different_overrides_are_shared(tmp_path: Path) -> None:
    """Separate retained choices do not appear as a shared override even when both entities are addressable."""
    config = restricted_config(tmp_path)
    _run_model_command(config, "expensive", OTHER)
    _run_model_command(config, "cheap", USER)
    config.agents["restricted"].access = ResponderAccessConfig(users=[USER, OTHER])

    shown = _run_model_command(config, "", USER)

    assert shown.startswith("This thread has overrides but no shared selectable override.")
    paths = runtime_paths_for(config)
    assert resolved_thread_models(config, paths) == {"helper": "cheap", "restricted": "expensive"}
