"""Tests for a room's `model` setting: `!room_model`, and the model it gives every agent, team and the router."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
from structlog.testing import capture_logs

import mindroom.commands.handler as handler_module
import mindroom.router.selection
from mindroom.commands.handler import CommandHandlerContext, handle_command
from mindroom.commands.parsing import Command, CommandType, command_parser, get_command_help
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ReasoningConfig
from mindroom.constants import tracking_dir
from mindroom.entity_resolution import entity_identity_registry
from mindroom.matrix.event_types import ROOM_SETTINGS_EVENT_TYPE
from mindroom.message_target import MessageTarget
from mindroom.room_settings import MODEL, resolve_room_model_override, write_room_setting
from mindroom.teams.members import resolve_exact_team_members
from mindroom.thread_models import set_thread_model_override
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.turn_model import ModelScope, resolve_turn_model
from tests.authorization_helpers import make_test_command_handler_context
from tests.bot_helpers import _matrix_room
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.room_settings_helpers import RoomStateHomeserver, set_room_model_override
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

ROOM_ID = "!room:localhost"


@dataclass(frozen=True)
class _RoomModelEvent:
    sender: str
    event_id: str
    body: str
    source: dict[str, dict[str, str]]


def _homeserver(admin: str = "@admin:localhost") -> RoomStateHomeserver:
    """A room whose only admin is ``admin``."""
    homeserver = RoomStateHomeserver()
    homeserver.events["m.room.power_levels", ""] = {"users": {admin: 100}, "users_default": 0}
    return homeserver


def _room_model_context(
    tmp_path: Path,
    client: AsyncMock,
    *,
    models: dict[str, ModelConfig] | None = None,
) -> CommandHandlerContext:
    config = bind_runtime_paths(
        Config(
            agents={"assistant": AgentConfig(display_name="Assistant", model="default")},
            models=models
            or {
                "default": ModelConfig(provider="openai", id="default-model"),
                "large": ModelConfig(provider="openai", id="large-model", context_window=32_000),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    return make_test_command_handler_context(
        client=client,
        config=config,
        runtime_paths=runtime_paths_for(config),
        logger=MagicMock(),
        stable_target=MessageTarget.resolve(ROOM_ID, None, "$event"),
        record_handled_turn=AsyncMock(),
        record_command_result=AsyncMock(),
        send_response=AsyncMock(return_value="$reply"),
    )


def _room_model_event(sender: str, body: str) -> _RoomModelEvent:
    return _RoomModelEvent(
        sender=sender,
        event_id="$event",
        body=body,
        source={"content": {"body": body}},
    )


@pytest.mark.parametrize(
    ("message", "expected_args"),
    [
        ("!room_model", ""),
        ("!room-model large", "large"),
        ("!roommodel reset", "reset"),
    ],
)
def test_room_model_command_parses_supported_spellings(message: str, expected_args: str) -> None:
    """Missing room-model parser support must not route valid commands as unknown."""
    command = command_parser.parse(message)

    assert command is not None
    assert command.type.value == "room_model"
    assert command.args["args_text"] == expected_args


@pytest.mark.parametrize("topic", ["room_model", "room-model", "roommodel"])
def test_room_model_help_accepts_supported_spellings(topic: str) -> None:
    """Missing help routing must not hide room-model scope and permissions."""
    help_text = get_command_help(topic)

    assert "**Room Model Command**" in help_text
    assert "room admin" in help_text.lower()
    assert "room default returns to configured room or entity models" in help_text.lower()
    assert "Thread overrides take precedence" in help_text


@pytest.mark.asyncio
async def test_room_model_command_sets_runtime_default_without_writing_config(tmp_path: Path) -> None:
    """Missing room state must not leave future room turns on entity config."""
    homeserver = _homeserver("@admin:localhost")
    client = homeserver.client()
    context = _room_model_context(tmp_path, client)
    config_before = context.runtime_paths.config_path.read_text(encoding="utf-8")
    command = Command(type=CommandType.ROOM_MODEL, args={"args_text": "large"}, raw_text="!room_model large")

    await handle_command(
        context=context,
        room=_matrix_room(ROOM_ID),
        event=_room_model_event("@admin:localhost", "!room_model large"),
        command=command,
        requester_user_id="@admin:localhost",
    )

    runtime_model = resolve_turn_model(
        context.config,
        context.runtime_paths,
        ModelScope(entity="assistant", room_id=ROOM_ID),
        None,
    )
    assert runtime_model.model_name == "large"
    assert runtime_model.context_window == 32_000
    assert homeserver.events[ROOM_SETTINGS_EVENT_TYPE, "model"] == {"value": "large"}
    assert context.runtime_paths.config_path.read_text(encoding="utf-8") == config_before


@pytest.mark.asyncio
async def test_room_model_command_reset_restores_configured_default(tmp_path: Path) -> None:
    """Missing reset support must not leave a removed room choice active."""
    homeserver = _homeserver("@admin:localhost")
    client = homeserver.client()
    context = _room_model_context(tmp_path, client)

    await handle_command(
        context=context,
        room=_matrix_room(ROOM_ID),
        event=_room_model_event("@admin:localhost", "!room_model large"),
        command=Command(
            type=CommandType.ROOM_MODEL,
            args={"args_text": "large"},
            raw_text="!room_model large",
        ),
        requester_user_id="@admin:localhost",
    )
    await handle_command(
        context=context,
        room=_matrix_room(ROOM_ID),
        event=_room_model_event("@admin:localhost", "!room_model reset"),
        command=Command(
            type=CommandType.ROOM_MODEL,
            args={"args_text": "reset"},
            raw_text="!room_model reset",
        ),
        requester_user_id="@admin:localhost",
    )

    runtime_model = resolve_turn_model(
        context.config,
        context.runtime_paths,
        ModelScope(entity="assistant", room_id=ROOM_ID),
        None,
    )
    assert runtime_model.model_name == "default"
    assert homeserver.events[ROOM_SETTINGS_EVENT_TYPE, "model"] == {}
    response = context.send_response.await_args.args[0]
    assert "override removed" in response
    assert "Room default returns to configured room or entity models" in response
    assert "Thread model overrides still take precedence" in response


@pytest.mark.asyncio
async def test_room_model_command_show_lists_state_and_available_models(tmp_path: Path) -> None:
    """Missing status support must not hide room state or valid model choices."""
    homeserver = _homeserver()
    client = homeserver.client()
    context = _room_model_context(tmp_path, client)

    await handle_command(
        context=context,
        room=_matrix_room(ROOM_ID),
        event=_room_model_event("@user:localhost", "!room_model"),
        command=Command(type=CommandType.ROOM_MODEL, args={"args_text": ""}, raw_text="!room_model"),
        requester_user_id="@user:localhost",
    )

    response = context.send_response.await_args.args[0]
    assert "No room model override" in response
    assert "configured room or entity models define the room default" in response
    assert "Thread model overrides still take precedence" in response
    assert "`default` (openai default-model)" in response
    assert "`large` (openai large-model)" in response


def test_room_model_setting_is_scoped_by_room(tmp_path: Path) -> None:
    """A room override must not leak into another room."""
    runtime_paths = test_runtime_paths(tmp_path)

    set_room_model_override(
        runtime_paths,
        room_id=ROOM_ID,
        model_name="large",
    )

    state = resolve_room_model_override(runtime_paths, ROOM_ID, configured_models={"default", "large"})
    other_state = resolve_room_model_override(
        runtime_paths,
        "!other:localhost",
        configured_models={"default", "large"},
    )
    assert state.active == "large"
    assert state.stale is None
    assert other_state.active is None


def test_a_model_this_runtime_lacks_is_kept_and_ignored_until_the_config_has_it(tmp_path: Path) -> None:
    """A setting naming no configured model is logged once and ignored, and applies once a reload configures it."""
    runtime_paths = test_runtime_paths(tmp_path)
    set_room_model_override(runtime_paths, room_id=ROOM_ID, model_name="later@high")

    with capture_logs() as logs:
        for _ in range(2):
            state = resolve_room_model_override(runtime_paths, ROOM_ID, configured_models={"default"})
            assert (state.active, state.stale) == (None, "later@high")
    assert [log["event"] for log in logs] == ["room_model_setting_ignored"]

    state = resolve_room_model_override(runtime_paths, ROOM_ID, configured_models={"default", "later@high"})
    assert (state.active, state.stale) == ("later@high", None)


def test_an_older_runtimes_model_file_ignores_corrupt_records_and_classifies_removed_models(tmp_path: Path) -> None:
    """Malformed or removed model names an older runtime stored must never become active runtime choices."""
    runtime_paths = test_runtime_paths(tmp_path)
    path = tracking_dir(runtime_paths) / "room_model_overrides.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                ROOM_ID: {"model": [], "set_at": "2026-08-15T00:00:00+00:00"},
                "!removed:localhost": {"model": "removed", "set_at": "2026-08-15T00:00:00+00:00"},
            },
        ),
        encoding="utf-8",
    )

    invalid = resolve_room_model_override(runtime_paths, ROOM_ID, configured_models={"default", "large"})
    stale = resolve_room_model_override(
        runtime_paths,
        "!removed:localhost",
        configured_models={"default", "large"},
    )
    assert invalid.active is None
    assert invalid.stale is None
    assert stale.active is None
    assert stale.stale == "removed"


def test_runtime_room_override_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Room runtime state must beat static room config while thread and explicit choices still win."""
    config = bind_runtime_paths(
        Config(
            agents={"assistant": AgentConfig(display_name="Assistant", model="default", rooms=["lobby"])},
            room_models={"lobby": "default"},
            models={
                "default": ModelConfig(provider="openai", id="default-model"),
                "large": ModelConfig(provider="openai", id="large-model", context_window=32_000),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    monkeypatch.setattr("mindroom.matrix.state.get_room_alias_from_id", lambda *_args: "lobby")
    set_room_model_override(
        runtime_paths,
        room_id=ROOM_ID,
        model_name="large",
    )

    assert (
        resolve_turn_model(config, runtime_paths, ModelScope(entity="assistant", room_id=ROOM_ID), None).model_name
        == "large"
    )

    thread_id = "$thread:localhost"
    set_thread_model_override(
        runtime_paths,
        thread_id=thread_id,
        model_name="default",
        entity_names=("assistant",),
        config=config,
    )
    assert (
        resolve_turn_model(
            config,
            runtime_paths,
            ModelScope(entity="assistant", room_id=ROOM_ID, thread_id=thread_id),
            None,
        ).model_name
        == "default"
    )
    assert (
        resolve_turn_model(
            config,
            runtime_paths,
            ModelScope(entity="assistant", room_id=ROOM_ID, thread_id=thread_id, explicit="large"),
            None,
        ).model_name
        == "large"
    )


@pytest.mark.asyncio
async def test_runtime_room_override_selects_router_model(tmp_path: Path) -> None:
    """Router selection must not bypass the room's runtime model default."""
    context = _room_model_context(tmp_path, AsyncMock())
    set_room_model_override(
        context.runtime_paths,
        room_id=ROOM_ID,
        model_name="large",
    )
    selected_models: list[str] = []

    def load_model(_config: Config, _runtime_paths: object, model_name: str, **_kwargs: object) -> ScriptedModel:
        selected_models.append(model_name)
        return ScriptedModel([answer(json.dumps({"entity_name": "assistant", "reasoning": "Only candidate"}))])

    with patch("mindroom.providers.registry.build_model_provider", side_effect=load_model):
        result = await mindroom.router.selection.suggest_responder(
            "Help me",
            ["assistant"],
            context.config,
            context.runtime_paths,
            room_id=ROOM_ID,
        )

    assert result is not None
    assert result.entity_name == "assistant"
    assert selected_models == ["large"]


@pytest.mark.asyncio
async def test_runtime_model_precedence_applies_to_materialized_team_members(tmp_path: Path) -> None:
    """Team members must use room defaults while retaining higher-priority thread choices."""
    context = _room_model_context(tmp_path, AsyncMock())
    set_room_model_override(
        context.runtime_paths,
        room_id=ROOM_ID,
        model_name="large",
    )

    members = await resolve_exact_team_members(
        ["assistant"],
        config=context.config,
        runtime_paths=context.runtime_paths,
        execution_identity=ToolExecutionIdentity(
            channel="matrix",
            agent_name="team",
            requester_id="@user:localhost",
            room_id=ROOM_ID,
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
        ),
        refresh_scheduler=None,
        active_model_names={
            "assistant": resolve_turn_model(
                context.config,
                context.runtime_paths,
                ModelScope(entity="assistant", room_id=ROOM_ID),
                None,
            ).model_name,
        },
    )
    assert members.build("assistant", members.model_names["assistant"]).spec.model.identity.id == "large-model"

    thread_id = "$thread:localhost"
    set_thread_model_override(
        context.runtime_paths,
        thread_id=thread_id,
        model_name="default",
        entity_names=("assistant",),
        config=context.config,
    )
    thread_members = await resolve_exact_team_members(
        ["assistant"],
        config=context.config,
        runtime_paths=context.runtime_paths,
        execution_identity=ToolExecutionIdentity(
            channel="matrix",
            agent_name="team",
            requester_id="@user:localhost",
            room_id=ROOM_ID,
            thread_id=thread_id,
            resolved_thread_id=thread_id,
            session_id=f"{ROOM_ID}:{thread_id}",
        ),
        refresh_scheduler=None,
        active_model_names={
            "assistant": resolve_turn_model(
                context.config,
                context.runtime_paths,
                ModelScope(entity="assistant", room_id=ROOM_ID, thread_id=thread_id),
                None,
            ).model_name,
        },
    )
    assert (
        thread_members.build("assistant", thread_members.model_names["assistant"]).spec.model.identity.id
        == "default-model"
    )


def test_stale_runtime_room_override_falls_back_to_static_room_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removed runtime aliases must not mask a still-valid static room model."""
    config = bind_runtime_paths(
        Config(
            agents={"assistant": AgentConfig(display_name="Assistant", model="large", rooms=["lobby"])},
            room_models={"lobby": "default"},
            models={
                "default": ModelConfig(provider="openai", id="default-model"),
                "large": ModelConfig(provider="openai", id="large-model"),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    monkeypatch.setattr("mindroom.matrix.state.get_room_alias_from_id", lambda *_args: "lobby")
    set_room_model_override(
        runtime_paths,
        room_id=ROOM_ID,
        model_name="removed",
    )

    runtime_model = resolve_turn_model(config, runtime_paths, ModelScope(entity="assistant", room_id=ROOM_ID), None)
    assert runtime_model.model_name == "default"


def test_static_room_model_applies_to_a_room_listed_by_room_id(tmp_path: Path) -> None:
    """A room MindRoom did not create gets its authored room model through its ! room ID."""
    config = bind_runtime_paths(
        Config(
            agents={"assistant": AgentConfig(display_name="Assistant", model="large")},
            room_models={ROOM_ID: "default"},
            models={
                "default": ModelConfig(provider="openai", id="default-model"),
                "large": ModelConfig(provider="openai", id="large-model"),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)

    room_model = resolve_turn_model(config, runtime_paths, ModelScope(entity="assistant", room_id=ROOM_ID), None)
    assert room_model.model_name == "default"


@pytest.mark.asyncio
async def test_room_model_command_rejects_non_admin_without_changing_state(tmp_path: Path) -> None:
    """A regular room member must not change defaults for every conversation."""
    homeserver = _homeserver("@admin:localhost")
    client = homeserver.client()
    context = _room_model_context(tmp_path, client)

    await handle_command(
        context=context,
        room=_matrix_room(ROOM_ID),
        event=_room_model_event("@user:localhost", "!room_model large"),
        command=Command(
            type=CommandType.ROOM_MODEL,
            args={"args_text": "large"},
            raw_text="!room_model large",
        ),
        requester_user_id="@user:localhost",
    )

    state = resolve_room_model_override(context.runtime_paths, ROOM_ID, configured_models=context.config.models)
    assert state.active is None
    assert context.send_response.await_args.args[0] == "❌ Room admin only."


@pytest.mark.asyncio
async def test_room_model_command_accepts_admin_sender_for_bridged_requester(tmp_path: Path) -> None:
    """The Matrix sender's room admin power must authorize a bridged requester's command."""
    homeserver = _homeserver("@bridge-admin:localhost")
    client = homeserver.client()
    context = _room_model_context(tmp_path, client)

    await handle_command(
        context=context,
        room=_matrix_room(ROOM_ID),
        event=_room_model_event("@bridge-admin:localhost", "!room_model large"),
        command=Command(
            type=CommandType.ROOM_MODEL,
            args={"args_text": "large"},
            raw_text="!room_model large",
        ),
        requester_user_id="@puppet-user:localhost",
    )

    state = resolve_room_model_override(context.runtime_paths, ROOM_ID, configured_models=context.config.models)
    assert state.active == "large"


@pytest.mark.asyncio
async def test_room_model_command_ignores_room_power_of_an_entity_posting_for_a_human(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An agent's own room power must not authorize a command it posted on a human's behalf."""
    homeserver = _homeserver("@agent:localhost")
    client = homeserver.client()
    context = _room_model_context(tmp_path, client)
    monkeypatch.setattr(
        handler_module,
        "persisted_bot_user_ids",
        lambda _runtime_paths: frozenset({"@agent:localhost"}),
    )

    await handle_command(
        context=context,
        room=_matrix_room(ROOM_ID),
        event=_room_model_event("@agent:localhost", "!room_model large"),
        command=Command(
            type=CommandType.ROOM_MODEL,
            args={"args_text": "large"},
            raw_text="!room_model large",
        ),
        requester_user_id="@user:localhost",
    )

    state = resolve_room_model_override(context.runtime_paths, ROOM_ID, configured_models=context.config.models)
    assert state.active is None
    assert context.send_response.await_args.args[0] == "❌ Room admin only."


@pytest.mark.asyncio
async def test_room_model_command_reports_stale_override(tmp_path: Path) -> None:
    """Status must distinguish an ignored removed alias from no stored choice."""
    homeserver = _homeserver()
    client = homeserver.client()
    context = _room_model_context(tmp_path, client)
    homeserver.events[ROOM_SETTINGS_EVENT_TYPE, "model"] = {"value": "removed"}

    await handle_command(
        context=context,
        room=_matrix_room(ROOM_ID),
        event=_room_model_event("@user:localhost", "!room_model status"),
        command=Command(
            type=CommandType.ROOM_MODEL,
            args={"args_text": "status"},
            raw_text="!room_model status",
        ),
        requester_user_id="@user:localhost",
    )

    assert "Stored room model override `removed` is unavailable and ignored" in context.send_response.await_args.args[0]


@pytest.mark.asyncio
async def test_room_model_command_configured_reset_name_sets_model(tmp_path: Path) -> None:
    """A configured model named reset must remain selectable instead of clearing state."""
    homeserver = _homeserver("@admin:localhost")
    client = homeserver.client()
    context = _room_model_context(
        tmp_path,
        client,
        models={
            "default": ModelConfig(provider="openai", id="default-model"),
            "reset": ModelConfig(provider="openai", id="reset-model"),
        },
    )

    await handle_command(
        context=context,
        room=_matrix_room(ROOM_ID),
        event=_room_model_event("@admin:localhost", "!room_model reset"),
        command=Command(
            type=CommandType.ROOM_MODEL,
            args={"args_text": "reset"},
            raw_text="!room_model reset",
        ),
        requester_user_id="@admin:localhost",
    )

    state = resolve_room_model_override(context.runtime_paths, ROOM_ID, configured_models=context.config.models)
    assert state.active == "reset"


@pytest.mark.asyncio
async def test_room_model_command_unknown_name_lists_available_models(tmp_path: Path) -> None:
    """An invalid choice must leave state unchanged and provide actionable choices."""
    homeserver = _homeserver()
    client = homeserver.client()
    context = _room_model_context(tmp_path, client)

    await handle_command(
        context=context,
        room=_matrix_room(ROOM_ID),
        event=_room_model_event("@user:localhost", "!room_model missing"),
        command=Command(
            type=CommandType.ROOM_MODEL,
            args={"args_text": "missing"},
            raw_text="!room_model missing",
        ),
        requester_user_id="@user:localhost",
    )

    response = context.send_response.await_args.args[0]
    state = resolve_room_model_override(context.runtime_paths, ROOM_ID, configured_models=context.config.models)
    assert state.active is None
    assert "Unknown model `missing`" in response
    assert "`default` (openai default-model)" in response
    assert "`large` (openai large-model)" in response


async def _run_room_model_command(
    context: CommandHandlerContext,
    sender: str,
    args_text: str,
    *,
    room: nio.MatrixRoom | None = None,
) -> str:
    """Run `!room_model <args_text>` as ``sender`` and return the reply."""
    body = f"!room_model {args_text}".strip()
    await handle_command(
        context=context,
        room=room or _matrix_room(ROOM_ID),
        event=_room_model_event(sender, body),
        command=Command(type=CommandType.ROOM_MODEL, args={"args_text": args_text}, raw_text=body),
        requester_user_id=sender,
    )
    return context.send_response.await_args.args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "answer"),
    [
        ("M_FORBIDDEN", "I need moderator rights in this room to change the room model."),
        ("M_UNKNOWN", "❌ The room did not take the change. Run the command again to retry."),
    ],
)
async def test_room_model_command_says_when_the_room_refuses_the_change(
    tmp_path: Path,
    status_code: str,
    answer: str,
) -> None:
    """An admin's change the room refuses from its steward leaves the model as it was and says what would help."""
    client = _homeserver().client()
    client.room_put_state.side_effect = None
    client.room_put_state.return_value = nio.RoomPutStateError("refused", status_code)
    context = _room_model_context(tmp_path, client)

    assert await _run_room_model_command(context, "@admin:localhost", "large") == answer
    state = resolve_room_model_override(context.runtime_paths, ROOM_ID, configured_models=context.config.models)
    assert state == (None, None)


@pytest.mark.asyncio
async def test_room_model_command_reads_the_room_before_it_answers(tmp_path: Path) -> None:
    """`/room_model` shows a client's change the runtime's copy missed, and claims no model it could not read."""
    homeserver = _homeserver()
    client = homeserver.client()
    context = _room_model_context(tmp_path, client)
    set_room_model_override(context.runtime_paths, room_id=ROOM_ID, model_name="default")
    homeserver.events[ROOM_SETTINGS_EVENT_TYPE, "model"] = {"value": "large"}

    assert "uses the `large` override" in await _run_room_model_command(context, "@user:localhost", "show")
    assert await _run_room_model_command(context, "@admin:localhost", "reset") != "This room has no model override."
    assert await _run_room_model_command(context, "@admin:localhost", "reset") == "This room has no model override."

    client.room_get_state_event.side_effect = None
    client.room_get_state_event.return_value = nio.RoomGetStateEventError("unavailable", "M_UNKNOWN")
    assert await _run_room_model_command(context, "@user:localhost", "") == (
        "❌ Could not read this room's model setting. Try again."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("has_override", [True, False])
async def test_room_model_reset_checks_power_after_reading_state(tmp_path: Path, has_override: bool) -> None:
    """A demotion during the model read must prevent a reset or its no-op acknowledgement."""
    homeserver = _homeserver()
    key = ROOM_SETTINGS_EVENT_TYPE, "model"
    original = {"value": "large"} if has_override else {}
    homeserver.events[key] = original
    client = homeserver.client()
    context = _room_model_context(tmp_path, client)
    read_state = client.room_get_state_event.side_effect

    async def read(room_id: str, event_type: str, state_key: str = "") -> object:
        result = await read_state(room_id, event_type, state_key)
        if (event_type, state_key) == key:
            homeserver.events["m.room.power_levels", ""] = {"users_default": 0}
        return result

    client.room_get_state_event.side_effect = read
    assert await _run_room_model_command(context, "@admin:localhost", "reset") == "❌ Room admin only."
    assert homeserver.events[key] == original
    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["global-only", "configured", "joined"])
async def test_room_model_filters_before_writing_even_outside_setters_scope(
    tmp_path: Path,
    scope: str,
) -> None:
    """Room selection includes an inaccessible responder's policy and applies global chat policy by itself."""
    homeserver = _homeserver()
    client = homeserver.client()
    context = _room_model_context(tmp_path, client)
    context.config.models["default"].tags = ["local"]
    room = _matrix_room(ROOM_ID)
    context.config.models["large"].reasoning = ReasoningConfig(levels=["low", "high"], default="low")
    if scope != "global-only":
        responder = context.config.agents["assistant"]
        if scope == "configured":
            responder.rooms = [ROOM_ID]
        else:
            registry = entity_identity_registry(context.config, context.runtime_paths)
            room.add_member(registry.current_id("assistant").full_id, None, None)
        responder.access = ResponderAccessConfig(users=["@someone-else:localhost"], current_room_members=False)
        responder.allow_ai_tags = ["local"]
    else:
        context.config.agents.clear()
        context.config.ai_policy = AIPolicyConfig(default="any", purposes={"chat": ["local"]})
    state = (ROOM_SETTINGS_EVENT_TYPE, "model")
    homeserver.events[state] = {"value": "default"}
    admin = "@admin:localhost"
    assert "not allowed" in await _run_room_model_command(context, admin, "large@high", room=room)
    assert homeserver.events[state] == {"value": "default"}
    assert "large-model" not in await _run_room_model_command(context, admin, "list", room=room)
    client.room_put_state.assert_not_awaited()
    assert (await _run_room_model_command(context, admin, "reset", room=room)).startswith("✅")
    assert (await _run_room_model_command(context, admin, "default", room=room)).startswith("✅")


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_at", ["power", "write-lock"])
async def test_room_model_rechecks_config_before_the_state_put(tmp_path: Path, wait_at: str) -> None:
    """A change while power or the shared write lock is pending must not reach Matrix."""
    homeserver = _homeserver()
    client = homeserver.client()
    context = _room_model_context(tmp_path, client)
    current = context.config
    context = replace(context, current_config=lambda: current)
    newer = current.model_copy(deep=True)
    newer.ai_policy = AIPolicyConfig(default=[], purposes={})
    read_power = asyncio.Event()
    release = asyncio.Event()
    read_state = client.room_get_state_event.side_effect
    write_state = client.room_put_state.side_effect

    async def power(*args: object, **kwargs: object) -> object:
        read_power.set()
        if wait_at == "power":
            await release.wait()
        return await read_state(*args, **kwargs)

    started = asyncio.Event()

    async def earlier_put(*args: object, **kwargs: object) -> object:
        started.set()
        await release.wait()
        return await write_state(*args, **kwargs)

    client.room_get_state_event.side_effect = power
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        if wait_at == "write-lock":
            tasks.create_task(
                write_room_setting(MODEL, client, context.runtime_paths, ROOM_ID, "default", put_state=earlier_put),
            )
            await started.wait()
        change = tasks.create_task(_run_room_model_command(context, "@admin:localhost", "large"))
        await read_power.wait()
        current = newer
        release.set()
    assert change.result().startswith("❌")
    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_room_model_refuses_an_incomplete_roster_but_can_reset(tmp_path: Path) -> None:
    """A lazy roster may not yet show a joined responder that restricts the room choice."""
    homeserver = _homeserver()
    client = homeserver.client()
    context = _room_model_context(tmp_path, client)
    context.config.agents["assistant"].allow_ai_tags = ["local"]
    room = _matrix_room(ROOM_ID, members_synced=False)
    state = ROOM_SETTINGS_EVENT_TYPE, "model"
    homeserver.events[state] = {"value": "default"}
    admin = "@admin:localhost"
    assert "membership" in await _run_room_model_command(context, admin, "large", room=room)
    assert homeserver.events[state] == {"value": "default"}
    client.room_put_state.assert_not_awaited()
    assert (await _run_room_model_command(context, admin, "reset", room=room)).startswith("✅")
