"""Exercise room locks through Matrix commands and authenticated model discovery."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import nio
import pytest
from structlog.testing import capture_logs

from mindroom.commands.handler import handle_command
from mindroom.commands.parsing import command_parser
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.judgment import TypeSafeJudgmentConfig
from mindroom.config.knowledge import KnowledgeRerankerConfig
from mindroom.config.models import ModelConfig, ReasoningConfig, ToolConfigEntry
from mindroom.config.voice import VoiceSTTConfig
from mindroom.entity_resolution import entity_identity_registry
from mindroom.matrix.event_types import ROOM_SETTINGS_EVENT_TYPE
from mindroom.mcp.config import MCPServerConfig
from mindroom.message_target import MessageTarget
from mindroom.model_selection import (
    MODEL_SELECTION_CONTENT_KEY,
    MODEL_SELECTION_RESULT_CONTENT_KEY,
    THREAD_MODEL_CONTENT_KEY,
)
from mindroom.room_model_lock_status import external_tool_agents
from mindroom.room_model_policy import resolve_room_model_policy, strict_outbound_ai_scope
from mindroom.thread_models import resolve_thread_model_override, set_thread_model_override
from tests.authorization_helpers import make_test_command_handler_context
from tests.bot_helpers import _matrix_room, unique_room_send_responses
from tests.conftest import drain_coalescing, install_model_providers, runtime_paths_for
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.identity_helpers import persist_entity_accounts
from tests.room_settings_helpers import ADMIN, RoomStateHomeserver, read_model_lock
from tests.test_model_catalog_receiver import receiver_setup, request
from tests.test_model_selection_scope import ROOM, USER, joined_response, picker_setup, root_event
from tests.test_room_models import _room_model_context, _run_room_model_command
from tests.test_thread_models import _conversation_event, _fork_bot, _join_model_test_bot
from tests.turn_dispatch_helpers import dispatch_test_turn

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")

_LOCK = (ROOM_SETTINGS_EVENT_TYPE, "allowed_models")
_MODEL = (ROOM_SETTINGS_EVENT_TYPE, "model")
_URLS = tuple(f"http://127.0.0.1:{port}/v1" for port in range(9911, 9916))
_LEVELS = ReasoningConfig(levels=["low", "high"], default="low")


def _models(config: Config) -> None:
    config.models.update(
        local=ModelConfig(provider="openai", id="local-model", host=_URLS[0], reasoning=_LEVELS),
        fast=ModelConfig(provider="openai", id="fast-model", extra_kwargs={"base_url": _URLS[1]}),
    )


def _services(config: Config) -> None:
    config.voice.stt = VoiceSTTConfig(provider="openai_compatible", host=_URLS[2], allow_in_locked_rooms=True)
    config.reranker = KnowledgeRerankerConfig(provider="cohere", url=_URLS[3], model="test-reranker")
    config.memory.embedder.config.host = _URLS[4]
    config.memory.embedder.allow_in_locked_rooms = True
    config.judgments["default"] = TypeSafeJudgmentConfig(provider="typesafe")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("override", "configured", "authored", "expected"),
    [
        ("local@high", "fast", "large", "local"),
        ("removed", "fast", "local", "fast"),
        (None, None, "local@high", "local"),
    ],
)
async def test_lock_without_arguments_selects_resolved_base_alias(
    tmp_path: Path,
    override: str | None,
    configured: str | None,
    authored: str,
    expected: str,
) -> None:
    """Prefer live Matrix default, then YAML room default, then the responders' shared base."""
    homeserver = RoomStateHomeserver()
    context = _room_model_context(tmp_path, homeserver.client())
    _models(context.config)
    context.config.agents["assistant"].model = authored
    context.config.agents["assistant"].rooms = [ROOM]
    context.config.teams["reviewers"] = TeamConfig(
        display_name="Reviewers",
        role="Review replies",
        agents=["assistant"],
        rooms=[ROOM],
        model="local@low",
    )
    if override is not None:
        homeserver.events[_MODEL] = {"value": override}
    if configured is not None:
        context.config.room_models[ROOM] = configured

    reply = await _run_room_model_command(context, ADMIN, "lock")

    assert reply.startswith("✅")
    assert homeserver.events[_LOCK] == {"value": [expected]}
    assert resolve_room_model_policy(context.config, context.runtime_paths, ROOM).allowed_models == (expected,)


@pytest.mark.asyncio
@pytest.mark.parametrize("rooms", [[], [ROOM]], ids=["no-configured-responders", "different-authored-bases"])
async def test_bare_lock_requires_a_single_authored_base(tmp_path: Path, rooms: list[str]) -> None:
    """An unrelated model called default cannot stand in for a missing or ambiguous room default."""
    homeserver = RoomStateHomeserver()
    client = homeserver.client()
    context = _room_model_context(tmp_path, client)
    _models(context.config)
    context.config.agents["assistant"].rooms = rooms
    context.config.teams["reviewers"] = TeamConfig(
        display_name="Reviewers",
        role="Review replies",
        agents=["assistant"],
        rooms=rooms,
        model="fast",
    )

    reply = await _run_room_model_command(context, ADMIN, "lock")

    assert "Specify model aliases with `/room_model lock <model ...>`" in reply
    client.room_put_state.assert_not_awaited()
    assert _LOCK not in homeserver.events


@pytest.mark.asyncio
@pytest.mark.parametrize("alias", ["lock", "unlock", "status", "--unlock"])
async def test_exact_model_alias_takes_precedence_over_room_lock_verb(tmp_path: Path, alias: str) -> None:
    """A known alias sets only the Matrix default; explicit lock management remains available."""
    homeserver = RoomStateHomeserver()
    context = _room_model_context(tmp_path, homeserver.client())
    _models(context.config)
    context.config.models[alias] = ModelConfig(provider="openai", id="alias-model")
    assert (await _run_room_model_command(context, ADMIN, f"lock local {alias}")).startswith("✅")

    reply = await _run_room_model_command(context, ADMIN, alias)

    assert f"uses `{alias}`" in reply
    assert homeserver.events[_MODEL] == {"value": alias}
    assert homeserver.events[_LOCK] == {"value": ["local", alias]}
    assert "admin only" in await _run_room_model_command(context, USER, alias)
    assert f"Matrix lock: `local`, `{alias}`" in await _run_room_model_command(context, USER, "/status")
    assert "admin only" in await _run_room_model_command(context, USER, "/unlock")
    assert "Matrix model lock removed" in await _run_room_model_command(context, ADMIN, "/unlock")
    assert homeserver.events[_LOCK] == {}


@pytest.mark.asyncio
async def test_room_admin_can_narrow_but_not_remove_yaml_ceiling(tmp_path: Path) -> None:
    """Only admin writes; status is public; invalid writes do not touch either setting."""
    homeserver = RoomStateHomeserver()
    client = homeserver.client()
    context = _room_model_context(tmp_path, client)
    _models(context.config)
    _services(context.config)
    context.config.room_allowed_models[ROOM] = ["local", "fast"]
    context.config.room_models[ROOM] = "local"
    context.config.agents["assistant"].tools = [ToolConfigEntry(name="browser")]
    # The cached room missed the agent's join; use the shared authoritative roster for the warning.
    client.rooms = {ROOM: _matrix_room(ROOM, "@bot:localhost", user_ids=(ADMIN, USER))}
    client.joined_members.return_value = joined_response("@mindroom_assistant:localhost", ADMIN, USER)

    for command in ("lock local", "unlock", "fast"):
        assert "admin only" in await _run_room_model_command(context, USER, command)
    for command in ("lock local local", "lock local@high", "lock absent", "lock default"):
        assert (await _run_room_model_command(context, ADMIN, command)).startswith("❌"), command
    client.room_put_state.assert_not_awaited()

    locked = await _run_room_model_command(context, ADMIN, "lock fast local")
    assert "external tools" in locked.lower()
    assert "`assistant`" in locked
    assert homeserver.events[_LOCK] == {"value": ["fast", "local"]}
    status = await _run_room_model_command(context, USER, "status")
    for line in (
        "Room default: `local`",
        "YAML ceiling: `local`, `fast`",
        "Matrix lock: `fast`, `local`",
        "Effective models: `fast`, `local`",
        "embedder: allowed",
        "reranker: skipped",
        "stt: allowed",
        "judgments_default: abstained",
        "external tools",
    ):
        assert line in status, status
    assert all(url not in status and url not in locked for url in _URLS)

    assert "Permitted models: `fast`, `local`" in await _run_room_model_command(context, ADMIN, "default")
    assert _MODEL not in homeserver.events
    assert (await _run_room_model_command(context, ADMIN, "local@high")).startswith("✅")
    assert homeserver.events[_MODEL] == {"value": "local@high"}
    assert "YAML ceiling remains active" in await _run_room_model_command(context, ADMIN, "unlock")
    assert homeserver.events[_LOCK] == {}
    assert resolve_room_model_policy(context.config, context.runtime_paths, ROOM).allowed_models == ("local", "fast")


@pytest.mark.asyncio
async def test_bare_lock_does_not_switch_a_working_matrix_lock_to_the_forbidden_default(tmp_path: Path) -> None:
    """An admin must explicitly type the alias to switch away from an already locked room's allowed set."""
    homeserver = RoomStateHomeserver()
    context = _room_model_context(tmp_path, homeserver.client())
    _models(context.config)
    context.config.room_models[ROOM] = "default"
    assert (await _run_room_model_command(context, ADMIN, "lock local")).startswith("✅")

    reply = await _run_room_model_command(context, ADMIN, "lock")

    assert "Specify model aliases" in reply
    assert homeserver.events[_LOCK] == {"value": ["local"]}
    assert (await _run_room_model_command(context, ADMIN, "lock default")).startswith("✅")
    assert homeserver.events[_LOCK] == {"value": ["default"]}

    # A broken Matrix lock may be repaired implicitly from the raw default.
    homeserver.events[_LOCK] = {"value": ["removed"]}
    assert (await _run_room_model_command(context, ADMIN, "lock")).startswith("✅")
    assert homeserver.events[_LOCK] == {"value": ["default"]}


@pytest.mark.asyncio
async def test_unverified_matrix_lock_requires_explicit_change(tmp_path: Path) -> None:
    """A cold-start read failure cannot implicitly replace a not-yet-seen Matrix lock."""
    homeserver = RoomStateHomeserver()
    homeserver.events[_LOCK] = {"value": ["local"]}
    client = homeserver.client()
    read_state = client.room_get_state_event.side_effect
    context = _room_model_context(tmp_path, client)
    _models(context.config)
    context.config.room_models[ROOM] = "default"

    async def read_with_unavailable_lock(room_id: str, event_type: str, state_key: str = "") -> object:
        if (event_type, state_key) == _LOCK:
            return nio.RoomGetStateEventError("Unavailable", "M_UNKNOWN", room_id=room_id)
        return await read_state(room_id, event_type, state_key)

    client.room_get_state_event.side_effect = read_with_unavailable_lock
    with strict_outbound_ai_scope():
        reply = await _run_room_model_command(context, ADMIN, "lock")
        assert "Could not verify" in reply
        assert "Specify model aliases" in reply
        assert "Could not verify" in await _run_room_model_command(context, ADMIN, "local")
        client.room_put_state.assert_not_awaited()
        assert homeserver.events[_LOCK] == {"value": ["local"]}
        assert (await _run_room_model_command(context, ADMIN, "lock default")).startswith("✅")
        assert homeserver.events[_LOCK] == {"value": ["default"]}
        assert (await _run_room_model_command(context, ADMIN, "unlock")).startswith("✅")
        assert homeserver.events[_LOCK] == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["!model list", "!room_model"])
async def test_unlocked_model_command_still_runs_message_received_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    """In an unlocked room, even the room lock controls can be suppressed by a hook."""
    bot = _fork_bot(tmp_path)
    bot.config.agents["code"].access = ResponderAccessConfig(users=[USER])
    room = _matrix_room(ROOM, bot.matrix_id.full_id, user_ids=(bot.matrix_id.full_id, USER))
    client = _join_model_test_bot(bot, room)
    hooks = AsyncMock(return_value=True)
    monkeypatch.setattr(bot._turn_dispatcher.deps.ingress_hook_runner, "emit_message_received_hooks", hooks)

    event = _conversation_event(bot, "$model", command)
    await dispatch_test_turn(bot._turn_dispatcher, room, event, USER)

    hooks.assert_awaited_once()
    client.room_send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("invalid", "ceiling", "command", "expected", "reason"),
    [
        ({"value": []}, None, "unlock", {}, "Malformed"),
        ({"value": ["removed"]}, None, "lock local", {"value": ["local"]}, "no configured models"),
        ({"value": ["default"]}, ["local"], "lock local", {"value": ["local"]}, "no configured models"),
    ],
    ids=["malformed", "stale", "empty-intersection"],
)
async def test_bot_dispatch_can_inspect_and_repair_fail_closed_rooms_without_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    invalid: dict[str, object],
    ceiling: list[str] | None,
    command: str,
    expected: dict[str, object],
    reason: str,
) -> None:
    """Exercise the journal callback's settings read, bot ingress, command ownership and Matrix delivery."""
    bot = _fork_bot(tmp_path)
    _models(bot.config)
    if ceiling is not None:
        bot.config.room_allowed_models[ROOM] = ceiling
    bot.config.agents["code"].access = ResponderAccessConfig(users=[ADMIN])
    bot.orchestrator.steward = bot.agent_name
    bot.config.judgments["default"] = TypeSafeJudgmentConfig(provider="typesafe", allow_in_locked_rooms=True)
    room = _matrix_room(ROOM, bot.matrix_id.full_id, user_ids=(bot.matrix_id.full_id, ADMIN))
    client = _join_model_test_bot(bot, room)
    unique_room_send_responses(client)
    homeserver = RoomStateHomeserver()
    homeserver.events[_LOCK] = invalid
    state_client = homeserver.client()
    client.room_get_state_event.side_effect = state_client.room_get_state_event.side_effect
    client.room_put_state.side_effect = state_client.room_put_state.side_effect
    inference = ScriptedModel([answer("Unexpected inference")])
    install_model_providers(monkeypatch, dict.fromkeys(bot.config.models, inference))
    ingress_hooks = AsyncMock(return_value=True)
    monkeypatch.setattr(bot._turn_dispatcher.deps.ingress_hook_runner, "emit_message_received_hooks", ingress_hooks)

    with strict_outbound_ai_scope():
        for index, operation in enumerate(("status", command)):
            await bot._refresh_room_settings(ROOM)
            event = _conversation_event(bot, f"$command-{index}", f"!room_model {operation}")
            event.sender = ADMIN
            event.source["sender"] = ADMIN
            await bot._on_message(room, event)
        await drain_coalescing(bot)

    replies = [call.kwargs["content"].get("body", "") for call in client.room_send.await_args_list]
    assert any("fail-closed" in reply.lower() and reason in reply for reply in replies)
    assert any("✅" in reply for reply in replies), replies
    assert homeserver.events[_LOCK] == expected
    repaired = resolve_room_model_policy(bot.config, runtime_paths_for(bot.config), ROOM)
    assert repaired is None or not repaired.is_fail_closed
    assert not inference.requests
    ingress_hooks.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_closed", [False, True])
@pytest.mark.parametrize("structured", [False, True], ids=["typed", "structured"])
async def test_thread_model_commands_reject_an_explicit_choice_but_allow_reset(
    tmp_path: Path,
    fail_closed: bool,
    structured: bool,
) -> None:
    """A denied set must leave the saved override alone and a reset must still clear it."""
    client, config, paths, index, router, _ = picker_setup(tmp_path)
    _models(config)
    homeserver = RoomStateHomeserver()
    homeserver.events[_LOCK] = {"value": [] if fail_closed else ["local"]}
    client.room_get_state_event.side_effect = homeserver.client().room_get_state_event.side_effect
    await read_model_lock(client, paths, ROOM)
    context = make_test_command_handler_context(
        client=client,
        config=config,
        runtime_paths=paths,
        logger=MagicMock(),
        stable_target=MessageTarget.resolve(ROOM, "$root", "$command"),
        record_handled_turn=AsyncMock(),
        record_command_result=AsyncMock(),
        send_response=AsyncMock(return_value="$reply"),
        agent_reply_memberships=index,
    )
    set_thread_model_override(paths, thread_id="$root", model_name="local", entity_names=("helper",), config=config)

    for operation, model in (("set", "default"), ("reset", None)):
        body = f"!model {model or 'reset'}"
        content: dict[str, object] = {"body": body, "msgtype": "m.text"}
        if structured:
            content[MODEL_SELECTION_CONTENT_KEY] = {
                "version": 1,
                "runtime_user_id": router,
                "runtime_device_id": client.device_id,
                "operation": operation,
                **({"model": model} if model else {}),
            }
        event = root_event(event_id="$command", content=content)
        parsed = command_parser.parse(body)
        assert parsed is not None
        await handle_command(
            context=context,
            room=client.rooms[ROOM],
            event=event,
            command=parsed,
            requester_user_id=USER,
        )
        text = context.send_response.await_args.args[0]
        active = resolve_thread_model_override(paths, "$root", config=config).active
        if model is not None:
            assert text.startswith("❌")
            assert ("Permitted models: none" if fail_closed else "Permitted models: `local`") in text
            assert active == {"helper": "local"}
        else:
            assert text.startswith("✅")
            assert not active
        if structured:
            result = context.record_command_result.await_args.kwargs["extra_content"][
                MODEL_SELECTION_RESULT_CONTENT_KEY
            ]
            assert result["status"] == ("rejected" if model is not None else "applied")


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_closed", [False, True])
async def test_opening_picker_refuses_disallowed_model_before_running_a_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_closed: bool,
) -> None:
    """Do not silently switch to an inherited model when a composer explicitly picks a disallowed one."""
    bot = _fork_bot(tmp_path)
    _models(bot.config)
    bot.config.agents["code"].access = ResponderAccessConfig(users=[USER])
    room = _matrix_room(ROOM, bot.matrix_id.full_id, user_ids=(bot.matrix_id.full_id, USER))
    client = _join_model_test_bot(bot, room)
    unique_room_send_responses(client)
    homeserver = RoomStateHomeserver()
    homeserver.events[_LOCK] = {"value": [] if fail_closed else ["local"]}
    client.room_get_state_event.side_effect = homeserver.client().room_get_state_event.side_effect
    paths = runtime_paths_for(bot.config)
    await read_model_lock(client, paths, ROOM)
    model = ScriptedModel([answer("Unexpected inference")])
    install_model_providers(monkeypatch, dict.fromkeys(bot.config.models, model))
    opening = _conversation_event(
        bot,
        "$opening",
        "First prompt",
        **{
            THREAD_MODEL_CONTENT_KEY: {
                "version": 1,
                "runtime_user_id": client.user_id,
                "runtime_device_id": client.device_id,
                "model": "default",
            },
        },
    )
    with strict_outbound_ai_scope():
        await dispatch_test_turn(bot._turn_dispatcher, room, opening, USER)
        await drain_coalescing(bot)

    replies = [call.kwargs["content"].get("body", "") for call in client.room_send.await_args_list]
    allowed = "Permitted models: none" if fail_closed else "Permitted models: `local`"
    assert any(allowed in reply for reply in replies), replies
    assert not resolve_thread_model_override(paths, "$opening", config=bot.config).active
    assert not model.requests


@pytest.mark.asyncio
async def test_catalog_projects_policy_without_disclosing_endpoints_to_a_member(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cold discovery reports the YAML/Matrix intersection without copying any service config or raw error."""
    callback, client, current, sent, router, agent = receiver_setup(tmp_path, monkeypatch)
    config = current[0]
    _models(config)
    _services(config)
    config.room_allowed_models[ROOM] = ["local", "fast"]
    config.agents["helper"].tools = [ToolConfigEntry(name="google_calendar")]
    config.agents["internal"] = AgentConfig(
        display_name="Internal",
        tools=["matrix_api", "memory", "skill_manage", "openai", "matrix_voice_message"],
    )
    config.agents["elsewhere"] = AgentConfig(display_name="Elsewhere", tools=["browser"])
    paths = runtime_paths_for(config)
    persist_entity_accounts(config, paths)
    internal = entity_identity_registry(config, paths).current_id("internal").full_id
    client.joined_members.return_value = joined_response(router, USER, agent, internal)
    homeserver = RoomStateHomeserver()  # USER has no admin power.
    homeserver.events[_LOCK] = {"value": ["default", "local"]}
    homeserver.events[_MODEL] = {"value": "local@high"}
    client.room_get_state_event.side_effect = homeserver.client().room_get_state_event.side_effect

    with capture_logs() as logs:
        await callback(request())

    assert sent.call_args is not None, logs
    payload = sent.call_args.kwargs["content"]
    assert "room_model_lock" in payload["capabilities"]
    assert payload["room_policy"] == {
        "locked": True,
        "fail_closed": False,
        "fail_closed_reason": None,
        "allowed_models": ["local"],
        "config_allowed_models": ["local", "fast"],
        "matrix_allowed_models": ["default", "local"],
        "primary_redirect_model": "local",
        "services": {
            "embedder": {"status": "allowed"},
            "reranker": {"status": "skipped"},
            "stt": {"status": "allowed"},
            "judgments_default": {"status": "abstained"},
        },
        "external_tool_agents": ["helper"],
    }
    assert "http" not in json.dumps(payload)

    # Neither malformed content nor stale Matrix aliases should reflect a raw URL back to the requester.
    for index, value in enumerate((_URLS[0], [_URLS[0]], ["removed"])):
        homeserver.events[_LOCK] = {"value": value}
        await read_model_lock(client, paths, ROOM, force=True)
        await callback(request(request_id=f"bad-policy-{index}"))

        payload = sent.call_args.kwargs["content"]
        policy = payload["room_policy"]
        assert (policy["locked"], policy["fail_closed"], policy["allowed_models"]) == (True, True, [])
        assert policy["matrix_allowed_models"] == (None if index == 0 else ["removed"] if index == 2 else [])
        reason = "Malformed room allowed_models state" if index == 0 else "Room model lock permits no configured models"
        assert policy["fail_closed_reason"] == reason
        assert policy["primary_redirect_model"] is None
        assert policy["services"]["stt"] == {"status": "skipped"}
        assert "http" not in json.dumps(payload)

    # An explicit clear does not remove its operator ceiling.
    homeserver.events[_LOCK] = {}
    await read_model_lock(client, paths, ROOM, force=True)
    await callback(request(request_id="yaml-only"))
    policy = sent.call_args.kwargs["content"]["room_policy"]
    assert (policy["locked"], policy["matrix_allowed_models"], policy["allowed_models"]) == (
        True,
        None,
        ["local", "fast"],
    )

    config.room_allowed_models.clear()
    await callback(request(request_id="unlocked"))
    policy = sent.call_args.kwargs["content"]["room_policy"]
    assert policy["locked"] is False
    assert policy["fail_closed"] is False
    assert policy["allowed_models"] == []
    assert policy["config_allowed_models"] is policy["matrix_allowed_models"] is policy["fail_closed_reason"] is None
    assert policy["primary_redirect_model"] is None


def test_external_tool_warning_includes_network_and_host_paths(tmp_path: Path) -> None:
    """Flag each family's presence without invoking tools or advertising agents from another room."""
    _, config, paths, _, _, _ = picker_setup(tmp_path)
    config.mcp_servers["example"] = MCPServerConfig(transport="stdio", command="example-server")
    names = (
        "shell",
        "browser",
        "website",
        "serper",
        "mcp_example",
        "desktop",
        "google_calendar",
        "github",
        "slack",
        "atlassian",
        "email_invite",
        "homeassistant",
        "mem0",
        "zep",
        "duckdb",
    )
    for name in names:
        config.agents[f"agent_{name}"] = AgentConfig(display_name=name, tools=[name])
    config.agents["worker"] = AgentConfig(display_name="Worker", tailnet_ssh=True)
    config.agents["workspace_files"] = AgentConfig(display_name="Workspace files", tools=["filesystem"])
    config.agents["unrestricted_files"] = AgentConfig(
        display_name="Unrestricted files",
        tools=["filesystem"],
        file_access="unrestricted",
    )
    config.agents["elsewhere"] = AgentConfig(display_name="Elsewhere", tools=["browser"])
    persist_entity_accounts(config, paths)
    identities = entity_identity_registry(config, paths)
    joined = [identities.current_id(name).full_id for name in config.agents if name != "elsewhere"]

    expected = sorted([*(f"agent_{name}" for name in names), "unrestricted_files", "worker"])
    assert external_tool_agents(config, paths, joined) == expected
